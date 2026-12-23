"""Tests for color map view mode in the Three.js viewer."""

import re

import pytest
from fastapi.testclient import TestClient

from mathviz.preview.server import app, reset_cache, set_served_file


@pytest.fixture(autouse=True)
def _clean_state() -> None:
    """Reset server state between tests."""
    reset_cache()
    set_served_file(None)
    yield
    reset_cache()
    set_served_file(None)


@pytest.fixture
def html() -> str:
    """Fetch the viewer HTML once for all assertion tests."""
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    return resp.text


class TestColorMapViewModeOption:
    """Color Map appears as a view mode option."""

    def test_colormap_option_in_dropdown(self, html: str) -> None:
        """View mode dropdown contains a Color Map option."""
        assert 'value="colormap"' in html

    def test_colormap_option_label(self, html: str) -> None:
        """Color Map option has descriptive label text."""
        assert "Color Map" in html


class TestColorMapControlsVisibility:
    """The color map controls start hidden and include the metric and gradient
    selectors."""

    def test_colormap_controls_hidden_by_default(self, html: str) -> None:
        """Color map controls are hidden when not in color map mode."""
        assert re.search(
            r'id="colormap-controls"[^>]*style="display:none"', html
        ), "Colormap controls should be hidden by default"

    def test_metric_selector_exists(self, html: str) -> None:
        """Metric selector dropdown is present."""
        assert 'id="colormap-metric"' in html

    def test_gradient_selector_exists(self, html: str) -> None:
        """Gradient selector dropdown is present."""
        assert 'id="colormap-gradient"' in html

    def test_enter_colormap_shows_controls(self, html: str) -> None:
        """The preview HTML contains colormap-controls, display and block in that order."""
        assert re.search(
            r"colormap-controls.*display.*block", html, re.DOTALL
        ), "enterColorMapMode should show colormap controls"


class TestHeightMetric:
    """Height metric colors vertices by Z coordinate."""

    def test_height_metric_option(self, html: str) -> None:
        """Height metric is available in the metric selector."""
        assert 'value="height"' in html
        assert "Height (Z)" in html

    def test_height_uses_z_coordinate(self, html: str) -> None:
        """Preview HTML reads posArray[i * 3 + 2], the Z coordinate."""
        assert re.search(
            r"posArray\[i \* 3 \+ 2\]", html
        ), "Height metric should read Z coordinate"


class TestDistanceMetric:
    """The Distance metric colors vertices by their distance from the origin."""

    def test_distance_metric_option(self, html: str) -> None:
        """Distance metric is available in the metric selector."""
        assert 'value="distance"' in html
        assert "Distance from Center" in html

    def test_distance_uses_sqrt(self, html: str) -> None:
        """Distance metric computes sqrt(x^2 + y^2 + z^2)."""
        assert re.search(
            r"Math\.sqrt\(x \* x \+ y \* y \+ z \* z\)", html
        ), "Distance metric should use Euclidean distance"


class TestMetricUpdateWithoutRegeneration:
    """Tests for updateColorMap and the selectors that should call it."""

    def test_update_color_map_function(self, html: str) -> None:
        """updateColorMap function exists for recoloring in place."""
        assert "function updateColorMap" in html

    def test_metric_change_calls_update(self, html: str) -> None:
        """In the preview HTML, updateColorMap appears after colormap-metric."""
        assert re.search(
            r"colormap-metric.*updateColorMap", html, re.DOTALL
        ), "Metric change should trigger updateColorMap"

    def test_gradient_change_calls_update(self, html: str) -> None:
        """In the preview HTML, updateColorMap appears after colormap-gradient."""
        assert re.search(
            r"colormap-gradient.*updateColorMap", html, re.DOTALL
        ), "Gradient change should trigger updateColorMap"


class TestGradientPresets:
    """The selector offers gradient presets and a custom gradient."""

    @pytest.mark.parametrize("name", ["viridis", "inferno", "coolwarm", "rainbow"])
    def test_gradient_preset_option(self, html: str, name: str) -> None:
        """Each gradient preset is defined and available in the selector."""
        assert name in html
        assert f'value="{name}"' in html

    def test_custom_gradient(self, html: str) -> None:
        """The custom gradient option includes color pickers for the start and end colors."""
        assert 'value="custom"' in html
        assert 'id="colormap-start-color"' in html
        assert 'id="colormap-end-color"' in html

    def test_gradient_data_structure(self, html: str) -> None:
        """Preview HTML defines a COLORMAP_GRADIENTS object."""
        assert "COLORMAP_GRADIENTS" in html
        assert re.search(
            r"COLORMAP_GRADIENTS\s*=\s*\{", html
        ), "COLORMAP_GRADIENTS object should be defined"


class TestColorMapWithGeometryTypes:
    """Points and mesh materials are created with vertexColors: true."""

    def test_applies_to_points(self, html: str) -> None:
        """Preview HTML creates a PointsMaterial with vertexColors: true."""
        assert re.search(
            r"PointsMaterial\(\{[^}]*vertexColors:\s*true", html
        ), "PointsMaterial with vertexColors should be created"

    def test_applies_to_meshes(self, html: str) -> None:
        """Preview HTML creates a MeshStandardMaterial with vertexColors: true."""
        assert re.search(
            r"MeshStandardMaterial\(\{[^}]*vertexColors:\s*true", html
        ), "MeshStandardMaterial with vertexColors should be created"

    def test_buffer_attribute_for_colors(self, html: str) -> None:
        """The geometry stores vertex colors in a BufferAttribute."""
        assert re.search(
            r"setAttribute\('color'.*BufferAttribute", html, re.DOTALL
        ), "Color attribute should be set on geometry"


class TestExitColorMapMode:
    """Tests for exitColorMapMode and the switch away from Color Map mode."""

    def test_exit_function_exists(self, html: str) -> None:
        """exitColorMapMode function is defined."""
        assert "function exitColorMapMode" in html

    def test_exit_restores_materials(self, html: str) -> None:
        """Preview HTML contains preColormapMaterial."""
        assert "preColormapMaterial" in html

    def test_exit_disposes_colormap_materials(self, html: str) -> None:
        """Preview HTML calls child.material.dispose()."""
        assert re.search(
            r"child\.material\.dispose\(\)", html
        ), "Color map materials should be disposed on exit"

    def test_exit_removes_color_attribute(self, html: str) -> None:
        """Preview HTML calls deleteAttribute('color')."""
        assert re.search(
            r"deleteAttribute\('color'\)", html
        ), "Color attribute should be removed on exit"

    def test_exit_hides_controls(self, html: str) -> None:
        """The preview HTML contains exitColorMapMode, colormap-controls and none in that order."""
        assert re.search(
            r"exitColorMapMode.*colormap-controls.*none", html, re.DOTALL
        ), "Controls should be hidden when exiting colormap mode"

    def test_mode_transition_triggers_exit(self, html: str) -> None:
        """The preview HTML contains viewMode !== 'colormap', colormapActive and
        exitColorMapMode in that order."""
        assert re.search(
            r"viewMode !== 'colormap'.*colormapActive.*exitColorMapMode",
            html,
            re.DOTALL,
        ), "Switching away from colormap should call exitColorMapMode"


class TestColorMapMaterialLifecycle:
    """swapColormapMaterial disposes of the materials it replaces."""

    def test_swap_helper_exists(self, html: str) -> None:
        """swapColormapMaterial function is defined."""
        assert "function swapColormapMaterial" in html

    def test_swap_disposes_previous_colormap_material(self, html: str) -> None:
        """Preview HTML calls obj.material.dispose() after swapColormapMaterial."""
        assert re.search(
            r"swapColormapMaterial.*obj\.material\.dispose\(\)", html, re.DOTALL
        ), "swapColormapMaterial should dispose previous material on re-entry"

    def test_exit_scoped_to_modified_objects(self, html: str) -> None:
        """In the preview HTML, deleteAttribute('color') appears after
        if (child.userData.preColormapMaterial)."""
        assert re.search(
            r"if \(child\.userData\.preColormapMaterial\).*deleteAttribute\('color'\)",
            html,
            re.DOTALL,
        ), "Exit should only delete color attribute on objects it modified"


class TestColorMapNormalization:
    """The normalizing, gradient sampling and vertex color functions are defined."""

    def test_normalize_function(self, html: str) -> None:
        """normalizeValues function exists."""
        assert "function normalizeValues" in html

    def test_sample_gradient_function(self, html: str) -> None:
        """The preview defines sampleGradient to interpolate gradient colors."""
        assert "function sampleGradient" in html

    def test_build_vertex_colors_function(self, html: str) -> None:
        """buildVertexColors function is defined."""
        assert "function buildVertexColors" in html
