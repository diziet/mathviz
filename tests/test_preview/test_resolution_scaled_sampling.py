"""Tests for the Surface Cloud (resolution-scaled) view mode.

Verifies that resolution-scaled sampling scales density with resolution,
gives the same count at the default resolution as with no resolution given,
respects the sample cap, and leaves the default and dense requests and the
view-mode options in place.
"""

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mathviz.core.generator import register
from mathviz.core.math_object import MathObject, Mesh
from mathviz.generators.parametric.torus import TorusGenerator
from mathviz.pipeline.dense_sampling import (
    MAX_RESOLUTION_SCALED_SAMPLES,
    _compute_resolution_scale,
    apply_resolution_scaled_sampling,
)
from mathviz.preview.cache import compute_cache_key
from mathviz.preview.server import app, get_cache, reset_cache


def _ensure_torus_registered() -> None:
    """Re-register the torus generator if missing from the registry."""
    import mathviz.core.generator as gen_mod

    if "torus" not in gen_mod._alias_map:
        gen_mod._discovered = True
        register(TorusGenerator)


@pytest.fixture(autouse=True)
def _ensure_generators() -> None:
    """Register torus if the registry lacks it. Reset the cache before and after the test."""
    _ensure_torus_registered()
    reset_cache()
    yield
    reset_cache()


@pytest.fixture
def client() -> TestClient:
    """Return a FastAPI test client."""
    return TestClient(app)


def _torus_payload(**overrides: Any) -> dict[str, Any]:
    """Build a standard torus generation request."""
    payload: dict[str, Any] = {
        "generator": "torus",
        "params": {"major_radius": 1.0, "minor_radius": 0.4},
        "seed": 42,
    }
    payload.update(overrides)
    return payload


def _generate(client: TestClient, **overrides: Any) -> dict[str, Any]:
    """Run a generation request and return the JSON response."""
    resp = client.post("/api/generate", json=_torus_payload(**overrides))
    assert resp.status_code == 200
    return resp.json()


def _small_mesh() -> Mesh:
    """Create a small planar mesh (2 mm² area) for controlled tests."""
    vertices = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
    ], dtype=np.float64)
    faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    return Mesh(vertices=vertices, faces=faces)


def _sample_small_mesh(voxel_resolution: int = 128, **kwargs: Any) -> MathObject:
    """Apply resolution-scaled sampling to a small mesh at the given resolution."""
    obj = MathObject(generator_name="test", mesh=_small_mesh())
    return apply_resolution_scaled_sampling(
        obj,
        resolution_kwargs={"voxel_resolution": voxel_resolution},
        default_resolution={"voxel_resolution": 128},
        max_samples=500_000,
        **kwargs,
    )


class TestResolutionScaling:
    """Doubling voxel resolution roughly quadruples point count."""

    def test_double_resolution_quadruples_points(self) -> None:
        """At 2x the default resolution, the point count is roughly 4x the default count."""
        count_default = len(_sample_small_mesh(128).point_cloud.points)
        count_double = len(_sample_small_mesh(256).point_cloud.points)

        ratio = count_double / count_default
        assert ratio > 3.0, f"Expected ~4x, got {ratio:.1f}x"
        assert ratio < 5.0, f"Expected ~4x, got {ratio:.1f}x"

    def test_quadruple_resolution_16x_points(self) -> None:
        """At 4x the default resolution, the point count is roughly 16x the default count."""
        count_default = len(_sample_small_mesh(128).point_cloud.points)
        count_quad = len(_sample_small_mesh(512).point_cloud.points)

        ratio = count_quad / count_default
        assert ratio > 14.0, f"Expected ~16x, got {ratio:.1f}x"
        assert ratio < 18.0, f"Expected ~16x, got {ratio:.1f}x"


class TestDefaultResolutionMatchesNormal:
    """The default resolution gives the same point count as empty resolution_kwargs."""

    def test_default_resolution_matches_base_density(self) -> None:
        """voxel_resolution=128 and empty resolution_kwargs give the same point count."""
        obj = MathObject(generator_name="test", mesh=_small_mesh())

        # The explicit default resolution gives scale=1.0.
        result_scaled = _sample_small_mesh(128)

        # Direct call with same default resolution (also scale=1.0)
        result_direct = apply_resolution_scaled_sampling(
            obj,
            resolution_kwargs={},
            default_resolution={"voxel_resolution": 128},
        )

        assert len(result_scaled.point_cloud.points) == len(
            result_direct.point_cloud.points
        )

    def test_no_resolution_kwarg_uses_scale_1(self) -> None:
        """With empty resolution_kwargs, sampling returns a non-empty point cloud."""
        obj = MathObject(generator_name="test", mesh=_small_mesh())
        result = apply_resolution_scaled_sampling(
            obj,
            resolution_kwargs={},
            default_resolution={"voxel_resolution": 128},
            max_samples=500_000,
        )
        assert result.point_cloud is not None
        assert len(result.point_cloud.points) > 0


class TestSampleCountCap:
    """Sample count is capped at the configured maximum."""

    def test_cap_value(self) -> None:
        """The hard ceiling is configured at 5,000,000."""
        assert MAX_RESOLUTION_SCALED_SAMPLES == 5_000_000

    def test_cap_applied_in_function(self) -> None:
        """The sampling function respects a custom max_samples cap."""
        vertices = np.array([
            [0, 0, 0], [1000, 0, 0], [0, 1000, 0], [1000, 1000, 0],
        ], dtype=np.float64)
        faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
        mesh = Mesh(vertices=vertices, faces=faces)
        obj = MathObject(generator_name="test", mesh=mesh)

        result = apply_resolution_scaled_sampling(
            obj,
            resolution_kwargs={"voxel_resolution": 512},
            default_resolution={"voxel_resolution": 128},
            max_samples=100,
        )
        assert result.point_cloud is not None
        assert len(result.point_cloud.points) <= 100

    def test_server_respects_cap(self, client: TestClient) -> None:
        """The server limits the Surface Cloud point count to the sample cap."""
        data = _generate(
            client,
            sampling="resolution_scaled",
            resolution={"grid_resolution": 1024},
        )
        entry = get_cache().get(data["geometry_id"])
        assert entry is not None
        cloud = entry.math_object.point_cloud
        assert cloud is not None
        assert len(cloud.points) <= MAX_RESOLUTION_SCALED_SAMPLES


class TestExistingModesUnaffected:
    """Default and dense requests still succeed, and the view-mode options are present."""

    def test_default_sampling_unchanged(self, client: TestClient) -> None:
        """Default request (no sampling field) returns 200 with a geometry_id."""
        data = _generate(client)
        assert "geometry_id" in data

    def test_dense_sampling_unchanged(self, client: TestClient) -> None:
        """Dense mode (post_transform) returns 200 with a geometry_id."""
        data = _generate(client, sampling="post_transform")
        assert "geometry_id" in data

    def test_surface_cloud_option_present_in_html(
        self, client: TestClient
    ) -> None:
        """The Surface Cloud option is present in the dropdown."""
        resp = client.get("/")
        assert resp.status_code == 200
        assert '<option value="surface">Surface Cloud</option>' in resp.text

    def test_all_original_options_present(
        self, client: TestClient
    ) -> None:
        """All original view mode options are still present."""
        resp = client.get("/")
        html = resp.text
        for value in ("shaded", "wireframe", "vertex", "dense", "crystal", "colormap"):
            assert f'value="{value}"' in html


class TestResolutionScaledCacheKey:
    """Cache keys differ between resolution_scaled and other modes."""

    def test_cache_key_differs_from_default(self) -> None:
        """resolution_scaled and default produce different keys."""
        params: dict[str, Any] = {"major_radius": 1.0}
        key_default = compute_cache_key("torus", params, 42, {})
        key_hd = compute_cache_key(
            "torus", params, 42, {}, sampling="resolution_scaled",
        )
        assert key_default != key_hd

    def test_cache_key_differs_from_dense(self) -> None:
        """resolution_scaled and post_transform produce different keys."""
        params: dict[str, Any] = {"major_radius": 1.0}
        key_dense = compute_cache_key(
            "torus", params, 42, {}, sampling="post_transform",
        )
        key_hd = compute_cache_key(
            "torus", params, 42, {}, sampling="resolution_scaled",
        )
        assert key_dense != key_hd

    def test_server_caches_separately(self, client: TestClient) -> None:
        """The server caches default, dense, and surface results under separate keys."""
        default_data = _generate(client)
        dense_data = _generate(client, sampling="post_transform")
        hd_data = _generate(client, sampling="resolution_scaled")

        ids = {
            default_data["geometry_id"],
            dense_data["geometry_id"],
            hd_data["geometry_id"],
        }
        assert len(ids) == 3


class TestComputeResolutionScale:
    """Unit tests for _compute_resolution_scale."""

    def test_same_resolution_returns_1(self) -> None:
        """The scale is 1.0 when the resolution matches the default."""
        scale = _compute_resolution_scale(
            {"voxel_resolution": 128}, {"voxel_resolution": 128},
        )
        assert scale == pytest.approx(1.0)

    def test_double_returns_4(self) -> None:
        """The scale is 4.0 at twice the default resolution."""
        scale = _compute_resolution_scale(
            {"voxel_resolution": 256}, {"voxel_resolution": 128},
        )
        assert scale == pytest.approx(4.0)

    def test_half_returns_quarter(self) -> None:
        """The scale is 0.25 at half the default resolution."""
        scale = _compute_resolution_scale(
            {"voxel_resolution": 64}, {"voxel_resolution": 128},
        )
        assert scale == pytest.approx(0.25)

    def test_missing_key_returns_1(self) -> None:
        """Missing resolution key falls back to 1.0."""
        scale = _compute_resolution_scale({}, {"voxel_resolution": 128})
        assert scale == pytest.approx(1.0)

    def test_grid_resolution_works(self) -> None:
        """Works with grid_resolution parameter name."""
        scale = _compute_resolution_scale(
            {"grid_resolution": 256}, {"grid_resolution": 128},
        )
        assert scale == pytest.approx(4.0)


class TestLegacyViewModeMigration:
    """UiState migrates legacy 'hd_cloud' to 'surface'."""

    def test_hd_cloud_migrates_to_surface(self) -> None:
        """UiState accepts the legacy hd_cloud value and changes it to surface."""
        from mathviz.preview.server import UiState

        ui = UiState(view_mode="hd_cloud")
        assert ui.view_mode == "surface"

    def test_surface_accepted_directly(self) -> None:
        """UiState accepts the new 'surface' value without migration."""
        from mathviz.preview.server import UiState

        ui = UiState(view_mode="surface")
        assert ui.view_mode == "surface"
