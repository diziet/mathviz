"""Tests what the preview displays for usable volume when the page loads."""

from typing import Generator

import pytest
from fastapi.testclient import TestClient

from mathviz.core.container import Container
from mathviz.core.generator import register
from mathviz.generators.parametric.torus import TorusGenerator
from mathviz.preview.server import app, reset_cache


def _ensure_torus_registered() -> None:
    """Re-register the torus generator if missing from the registry."""
    import mathviz.core.generator as gen_mod

    if "torus" not in gen_mod._alias_map:
        gen_mod._discovered = True
        register(TorusGenerator)


# --- Fixtures ---


@pytest.fixture(autouse=True)
def _ensure_generators() -> Generator[None, None, None]:
    """Register torus if the registry lacks it. Reset the cache before and after the test."""
    _ensure_torus_registered()
    reset_cache()
    yield
    reset_cache()


@pytest.fixture
def client() -> TestClient:
    """Return a FastAPI test client."""
    return TestClient(app)


@pytest.fixture
def preview_html(client: TestClient) -> str:
    """Fetch the preview HTML once for assertion-only tests."""
    resp = client.get("/")
    assert resp.status_code == 200
    return resp.text


# --- Usable volume text in the initial HTML ---


class TestInitialUsableVolumeText:
    """The initial HTML uses a neutral placeholder for usable volume."""

    def test_initial_text_is_placeholder(self, preview_html: str) -> None:
        """The hardcoded placeholder shows no specific dimensions."""
        assert "Usable: — x — x — mm" in preview_html

    def test_no_stale_30mm_depth(self, preview_html: str) -> None:
        """Old 40mm-depth usable volume text (30mm) is not present."""
        assert "90 x 90 x 30" not in preview_html


# --- updateUsableVolume called on init ---


class TestUsableVolumeInitCall:
    """The page calls updateUsableVolume() during initialization."""

    def test_update_called_after_init_params(self, preview_html: str) -> None:
        """The page calls updateUsableVolume() after it applies the query parameters."""
        init_idx = preview_html.find("/* ── Init: load from URL params ── */")
        call_idx = preview_html.find("updateUsableVolume()", init_idx)
        parse_idx = preview_html.find("parseQueryParams()", init_idx)
        assert init_idx != -1, "Init section not found"
        assert call_idx != -1, "updateUsableVolume() not found after init"
        assert call_idx > parse_idx, (
            "updateUsableVolume() should be called after parseQueryParams()"
        )

    def test_update_function_exists(self, preview_html: str) -> None:
        """The updateUsableVolume function is defined in the HTML."""
        assert "function updateUsableVolume()" in preview_html


# --- Usable volume calculation ---


class TestUsableVolumeCalculation:
    """The usable dimension on each axis is dimension - 2 * margin."""

    def test_usable_volume_formula(self) -> None:
        """The usable dimension on each axis is dimension - 2*margin."""
        c = Container(
            width_mm=120, height_mm=80, depth_mm=60,
            margin_x_mm=10, margin_y_mm=5, margin_z_mm=3,
        )
        assert c.usable_volume == (100.0, 70.0, 54.0)

    def test_default_container_usable_volume(self) -> None:
        """Default container (100x100x100, 5mm margins) yields 90x90x90."""
        c = Container()
        assert c.usable_volume == (90.0, 90.0, 90.0)

    def test_js_formula_matches_python(self, preview_html: str) -> None:
        """The preview HTML uses the same formula as the Python Container class
        for each axis: dimension - 2 * margin."""
        assert "cp.width_mm - 2 * cp.margin_x_mm" in preview_html
        assert "cp.height_mm - 2 * cp.margin_y_mm" in preview_html
        assert "cp.depth_mm - 2 * cp.margin_z_mm" in preview_html


# --- Depth input updates usable volume ---


class TestDepthInputUpdatesVolume:
    """Changing the depth input updates the usable volume display."""

    def test_depth_input_has_event_listener(self, preview_html: str) -> None:
        """An input event on the depth field (dim-d) triggers updateUsableVolume."""
        assert 'id="dim-d"' in preview_html
        assert "dimD" in preview_html
        assert "[dimW, dimH, dimD]" in preview_html
        assert "addEventListener('input', updateUsableVolume)" in preview_html

    def test_margin_input_triggers_update(self, preview_html: str) -> None:
        """The preview HTML contains onMarginInput and an
        updateUsableVolume() call."""
        assert "onMarginInput" in preview_html
        assert "updateUsableVolume()" in preview_html
