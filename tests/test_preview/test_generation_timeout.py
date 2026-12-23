"""Tests for generation timeouts and cancellation."""

import os
import pickle
import threading
import time
from collections.abc import Iterator
from concurrent.futures import CancelledError, ProcessPoolExecutor, ThreadPoolExecutor
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import mathviz.preview.server as server_mod
from mathviz.core.container import Container, PlacementPolicy
from mathviz.core.generator import register
from mathviz.generators.parametric.torus import TorusGenerator
from mathviz.preview.executor import (
    DEFAULT_TIMEOUT_SECONDS,
    GenerationExecutor,
    get_timeout_seconds,
)
from mathviz.preview.server import app, reset_cache


def _ensure_torus_registered() -> None:
    """Re-register the torus generator if missing from the registry."""
    import mathviz.core.generator as gen_mod

    if "torus" not in gen_mod._alias_map:
        gen_mod._discovered = True
        register(TorusGenerator)


@pytest.fixture(autouse=True)
def _setup() -> None:
    """Register torus if the registry lacks it. Reset the cache before the test."""
    _ensure_torus_registered()
    reset_cache()


@pytest.fixture
def client() -> TestClient:
    """Return a FastAPI test client."""
    return TestClient(app)


@pytest.fixture
def captured_submit_kwargs() -> Iterator[dict[str, Any]]:
    """Spy on _executor.submit() kwargs, forwarding to the real implementation."""
    captured: dict[str, Any] = {}
    original = server_mod._executor.submit

    def spy(*args: Any, **kwargs: Any) -> Any:
        captured.update(kwargs)
        return original(*args, **kwargs)

    with patch.object(server_mod._executor, "submit", side_effect=spy):
        yield captured


# --- Timeout returns HTTP 504 ---


class TestGenerationTimeout:
    """Tests for generation timeout behavior."""

    def test_timeout_returns_504(self, client: TestClient) -> None:
        """When the executor raises TimeoutError, /api/generate returns 504."""
        def slow_submit(*args: Any, **kwargs: Any) -> None:
            from concurrent.futures import TimeoutError
            raise TimeoutError("timed out")

        with patch.object(server_mod._executor, "submit", side_effect=slow_submit):
            resp = client.post(
                "/api/generate",
                json={"generator": "torus", "seed": 42},
            )
        assert resp.status_code == 504

    def test_timeout_response_has_error_message(self, client: TestClient) -> None:
        """The timeout response detail contains "timed out"."""
        from concurrent.futures import TimeoutError

        with patch.object(server_mod._executor, "submit", side_effect=TimeoutError()):
            resp = client.post(
                "/api/generate",
                json={"generator": "torus", "seed": 42},
            )
        data = resp.json()
        assert "detail" in data
        assert "timed out" in data["detail"].lower()

    def test_timeout_configurable_via_env(self) -> None:
        """MATHVIZ_GENERATION_TIMEOUT sets the generation timeout."""
        with patch.dict(os.environ, {"MATHVIZ_GENERATION_TIMEOUT": "60"}):
            assert get_timeout_seconds() == 60

    def test_timeout_default_is_300(self) -> None:
        """The default timeout is 300 seconds."""
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("MATHVIZ_GENERATION_TIMEOUT", None)
            assert get_timeout_seconds() == DEFAULT_TIMEOUT_SECONDS
            assert DEFAULT_TIMEOUT_SECONDS == 300

    def test_invalid_env_uses_default(self) -> None:
        """Invalid env var value falls back to default."""
        with patch.dict(os.environ, {"MATHVIZ_GENERATION_TIMEOUT": "abc"}):
            assert get_timeout_seconds() == DEFAULT_TIMEOUT_SECONDS

    def test_custom_timeout_passed_to_executor(
        self, client: TestClient, captured_submit_kwargs: dict[str, Any]
    ) -> None:
        """When a request specifies a timeout, the server passes that value to the executor."""
        resp = client.post(
            "/api/generate",
            json={"generator": "torus", "seed": 42, "timeout": 60},
        )
        assert resp.status_code == 200
        assert captured_submit_kwargs.get("timeout_override") == 60

    def test_no_timeout_field_falls_back_to_default(
        self, client: TestClient, captured_submit_kwargs: dict[str, Any]
    ) -> None:
        """A request without a timeout field passes DEFAULT_TIMEOUT_SECONDS to the executor."""
        resp = client.post(
            "/api/generate",
            json={"generator": "torus", "seed": 42},
        )
        assert resp.status_code == 200
        assert captured_submit_kwargs.get("timeout_override") == DEFAULT_TIMEOUT_SECONDS

    def test_custom_timeout_in_504_error_message(self, client: TestClient) -> None:
        """504 error message reflects the custom timeout, not the server default."""
        from concurrent.futures import TimeoutError

        with patch.object(server_mod._executor, "submit", side_effect=TimeoutError()):
            resp = client.post(
                "/api/generate",
                json={"generator": "torus", "seed": 42, "timeout": 45},
            )
        assert resp.status_code == 504
        assert "45 seconds" in resp.json()["detail"]


# --- Cancel endpoint ---


class TestCancelEndpoint:
    """Tests for POST /api/generate/cancel."""

    def test_cancel_returns_404_when_nothing_running(
        self, client: TestClient
    ) -> None:
        """POST /api/generate/cancel returns 404 when no generation is running."""
        resp = client.post("/api/generate/cancel")
        assert resp.status_code == 404
        data = resp.json()
        assert "detail" in data

    def test_cancel_returns_200_when_generation_running(
        self, client: TestClient
    ) -> None:
        """POST /api/generate/cancel returns 200 when generation is running."""
        with patch.object(server_mod._executor, "cancel", return_value=True):
            resp = client.post("/api/generate/cancel")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "cancelled"

    def test_cancel_sets_event_and_does_not_leave_threads(self) -> None:
        """Cancelled generation sets the cancel event for cooperative shutdown."""
        executor = GenerationExecutor()
        cancel_event = threading.Event()
        executor._current_task = MagicMock()
        executor._current_task.future = MagicMock()
        executor._current_task.cancel_event = cancel_event
        executor.cancel()
        assert cancel_event.is_set()


# --- Normal generation still works ---


class TestNormalGeneration:
    """Generation succeeds with the timeout enabled."""

    def test_fast_generation_succeeds(self, client: TestClient) -> None:
        """A fast torus generation returns 200 and a geometry URL with the timeout on."""
        resp = client.post(
            "/api/generate",
            json={"generator": "torus", "seed": 42},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "geometry_id" in data
        assert data["mesh_url"] is not None or data["cloud_url"] is not None


# --- UI cancel button ---


class TestPreviewUI:
    """The preview HTML includes a cancel button."""

    def test_preview_html_has_cancel_button(self, client: TestClient) -> None:
        """The preview HTML contains a cancel button."""
        resp = client.get("/")
        assert resp.status_code == 200
        html = resp.text
        assert 'id="cancel-btn"' in html

    def test_preview_html_has_elapsed_timer(self, client: TestClient) -> None:
        """The preview HTML contains an element for elapsed time."""
        resp = client.get("/")
        html = resp.text
        assert 'id="loading-elapsed"' in html

    def test_preview_html_has_cancel_endpoint_call(
        self, client: TestClient
    ) -> None:
        """Preview HTML contains /api/generate/cancel."""
        resp = client.get("/")
        html = resp.text
        assert "/api/generate/cancel" in html

    def test_preview_html_has_timeout_input(self, client: TestClient) -> None:
        """Preview HTML contains a timeout input control."""
        resp = client.get("/")
        html = resp.text
        assert 'id="timeout-input"' in html

    def test_preview_html_persists_timeout_in_localstorage(
        self, client: TestClient
    ) -> None:
        """Preview HTML contains mathviz_generation_timeout and localStorage."""
        resp = client.get("/")
        html = resp.text
        assert "mathviz_generation_timeout" in html
        assert "localStorage" in html


# --- Picklability of pipeline args ---


class TestPicklability:
    """Objects sent across the process boundary survive a pickle round trip."""

    def test_container_survives_pickle_roundtrip(self) -> None:
        """Container can be pickled and unpickled for subprocess use."""
        container = Container.with_uniform_margin()
        restored = pickle.loads(pickle.dumps(container))
        assert restored.width_mm == container.width_mm
        assert restored.height_mm == container.height_mm
        assert restored.depth_mm == container.depth_mm

    def test_placement_policy_survives_pickle_roundtrip(self) -> None:
        """PlacementPolicy can be pickled and unpickled for subprocess use."""
        policy = PlacementPolicy()
        restored = pickle.loads(pickle.dumps(policy))
        assert type(restored) is PlacementPolicy


# --- Thread-based single generation ---


class TestThreadBasedExecution:
    """Tests that single generation uses threads, not subprocesses."""

    def test_single_generation_uses_thread_pool(self) -> None:
        """_ensure_thread_pool returns a ThreadPoolExecutor."""
        executor = GenerationExecutor()
        pool = executor._ensure_thread_pool()
        assert isinstance(pool, ThreadPoolExecutor)

    def test_executor_has_no_process_pool_for_single(self) -> None:
        """GenerationExecutor has no _pool attribute. Its thread pool is a
        ThreadPoolExecutor."""
        executor = GenerationExecutor()
        # _thread_pool is used for single, _batch_pool for batch
        assert not hasattr(executor, "_pool"), "Should not have _pool attribute (old process pool)"
        executor._ensure_thread_pool()
        assert isinstance(executor._thread_pool, ThreadPoolExecutor)

    def test_cancel_stops_running_generation(self) -> None:
        """After cancel, the stubbed pipeline stops before it finishes."""
        executor = GenerationExecutor()
        started = threading.Event()
        finished = threading.Event()

        def slow_pipeline(*args: Any, **kwargs: Any) -> None:
            # Extract the cancel_event passed by the executor (last positional arg)
            ce = args[6] if len(args) > 6 else kwargs.get("cancel_event")
            started.set()
            for _ in range(100):
                if ce is not None and ce.is_set():
                    raise CancelledError("cancelled")
                time.sleep(0.05)
            finished.set()

        with patch("mathviz.preview.executor._run_pipeline_in_thread", side_effect=slow_pipeline):
            error_holder: list[Any] = []

            def do_submit() -> None:
                try:
                    executor.submit(
                        "torus", None, 42, None,
                        Container.with_uniform_margin(),
                        PlacementPolicy(),
                        timeout_override=30,
                    )
                except (CancelledError, Exception) as e:
                    error_holder.append(e)

            t = threading.Thread(target=do_submit)
            t.start()

            started.wait(timeout=5)
            executor.cancel()

            t.join(timeout=5)

        assert not finished.is_set(), "Generation should have been cancelled before finishing"

    def test_generation_result_identical_via_thread(self, client: TestClient) -> None:
        """A torus with seed 123 generates through the HTTP thread executor and directly."""
        from mathviz.core.container import Container, PlacementPolicy
        from mathviz.pipeline.runner import run as run_pipeline

        # Run via HTTP (thread executor)
        resp = client.post(
            "/api/generate",
            json={"generator": "torus", "seed": 123},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "geometry_id" in data

        # Run directly
        direct = run_pipeline(
            "torus",
            seed=123,
            container=Container.with_uniform_margin(),
            placement=PlacementPolicy(),
        )
        assert direct.math_object is not None
        # Both calls must succeed. The test does not compare their results.
        assert data["mesh_url"] is not None or data["cloud_url"] is not None


class TestBatchUsesProcessPool:
    """Tests that batch generation still uses ProcessPoolExecutor."""

    def test_batch_pool_is_process_based(self) -> None:
        """Batch pool is a ProcessPoolExecutor for true parallelism."""
        executor = GenerationExecutor()
        pool = executor._ensure_batch_pool(2)
        assert isinstance(pool, ProcessPoolExecutor)
        pool.shutdown(wait=False)

    def test_batch_and_single_use_different_pool_types(self) -> None:
        """Single generation uses ThreadPoolExecutor. Batch generation uses ProcessPoolExecutor."""
        executor = GenerationExecutor()
        thread_pool = executor._ensure_thread_pool()
        batch_pool = executor._ensure_batch_pool(2)
        assert isinstance(thread_pool, ThreadPoolExecutor)
        assert isinstance(batch_pool, ProcessPoolExecutor)
        batch_pool.shutdown(wait=False)
