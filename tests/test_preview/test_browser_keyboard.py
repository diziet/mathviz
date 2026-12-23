"""Tests for keyboard navigation in the generator browser (Task 125).

Each test checks for substrings in the preview HTML. No test runs a script.
"""

from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from mathviz.core.generator import register
from mathviz.generators.parametric.torus import TorusGenerator
from mathviz.preview.server import app, reset_cache


def _ensure_torus_registered() -> None:
    """Re-register the torus generator if missing from the registry."""
    import mathviz.core.generator as gen_mod

    if "torus" not in gen_mod._alias_map:
        gen_mod._discovered = True
        register(TorusGenerator)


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
    """Fetch the preview HTML for the tests to check."""
    resp = client.get("/")
    assert resp.status_code == 200
    return resp.text


class TestCmdKOpens:
    """Cmd+K opens the browser modal."""

    def test_cmd_k_handler_present(self, preview_html: str) -> None:
        """Preview HTML contains openBrowser and at least one of metaKey or ctrlKey."""
        assert "metaKey" in preview_html or "ctrlKey" in preview_html
        assert "openBrowser" in preview_html

    def test_cmd_k_toggles_browser(self, preview_html: str) -> None:
        """Preview HTML compares key with 'k' and contains closeBrowser."""
        assert "key === 'k'" in preview_html or "key==='k'" in preview_html
        assert "closeBrowser" in preview_html


class TestNumberKeyCategories:
    """Number keys select categories by position."""

    def test_number_key_handler(self, preview_html: str) -> None:
        """Preview HTML contains handleBrowserDigit and parseInt(e.key."""
        assert "handleBrowserDigit" in preview_html
        assert "parseInt(e.key" in preview_html

    def test_select_by_number_function(self, preview_html: str) -> None:
        """Preview HTML contains selectBrowserItemByNumber and num - 1."""
        assert "selectBrowserItemByNumber" in preview_html
        assert "num - 1" in preview_html


class TestNumberKeyGenerators:
    """Number keys select generators within a category."""

    def test_number_keys_work_in_generator_view(
        self, preview_html: str
    ) -> None:
        """Preview HTML contains activateBrowserItem and selectBrowserItemByNumber."""
        assert "activateBrowserItem" in preview_html
        assert "selectBrowserItemByNumber" in preview_html

    def test_number_keys_skip_when_search_focused(
        self, preview_html: str
    ) -> None:
        """Preview HTML contains document.activeElement === browserSearch."""
        assert "document.activeElement === browserSearch" in preview_html


class TestTwoDigitInput:
    """Two-digit input (e.g. 1 2 within 500ms) selects item 12."""

    def test_digit_buffer_exists(self, preview_html: str) -> None:
        """Preview HTML contains browserDigitBuffer."""
        assert "browserDigitBuffer" in preview_html

    def test_digit_timeout_configured(self, preview_html: str) -> None:
        """Preview HTML contains both DIGIT_TIMEOUT_MS and 500."""
        assert "DIGIT_TIMEOUT_MS" in preview_html
        assert "500" in preview_html

    def test_two_digit_combination(self, preview_html: str) -> None:
        """Preview HTML checks browserDigitBuffer.length >= 2 and parses the buffer."""
        assert "browserDigitBuffer.length >= 2" in preview_html
        assert "parseInt(browserDigitBuffer, 10)" in preview_html

    def test_single_digit_timeout_fires(self, preview_html: str) -> None:
        """Preview HTML contains setTimeout and DIGIT_TIMEOUT_MS."""
        assert "setTimeout" in preview_html
        assert "DIGIT_TIMEOUT_MS" in preview_html

    def test_reset_digit_buffer_helper(self, preview_html: str) -> None:
        """Preview HTML contains resetDigitBuffer."""
        assert "resetDigitBuffer" in preview_html

    def test_digit_buffer_cleared_on_state_transitions(
        self, preview_html: str
    ) -> None:
        """Preview HTML has at least 5 occurrences of resetDigitBuffer()."""
        count = preview_html.count("resetDigitBuffer()")
        # openBrowser, closeBrowser, browserGoBack, and showCategoryGenerators call
        # resetDigitBuffer(). handleBrowserDigit calls it twice.
        assert count >= 5


class TestArrowKeyNavigation:
    """Arrow keys move focus through the grid."""

    def test_arrow_key_handler(self, preview_html: str) -> None:
        """Preview HTML contains handleBrowserArrowKey and the four arrow key names."""
        assert "handleBrowserArrowKey" in preview_html
        assert "ArrowUp" in preview_html
        assert "ArrowDown" in preview_html
        assert "ArrowLeft" in preview_html
        assert "ArrowRight" in preview_html

    def test_grid_column_detection(self, preview_html: str) -> None:
        """Preview HTML contains getBrowserGridColumns and Math.abs."""
        assert "getBrowserGridColumns" in preview_html
        assert "Math.abs" in preview_html

    def test_arrow_wrapping(self, preview_html: str) -> None:
        """Preview HTML contains % cards.length."""
        # ArrowRight uses (idx + 1) % cards.length to wrap from the last card to the first.
        assert "% cards.length" in preview_html


class TestEnterActivation:
    """Enter opens the focused category or loads the focused generator."""

    def test_enter_activates_focused(self, preview_html: str) -> None:
        """Preview HTML compares e.key with 'Enter'. It also contains activateBrowserItem
        and browserFocusedIndex."""
        assert "e.key === 'Enter'" in preview_html or "key==='Enter'" in preview_html
        assert "activateBrowserItem" in preview_html
        assert "browserFocusedIndex" in preview_html

    def test_enter_requires_focus(self, preview_html: str) -> None:
        """Preview HTML contains browserFocusedIndex >= 0."""
        assert "browserFocusedIndex >= 0" in preview_html


class TestEscapeNavigation:
    """Escape goes back from category detail, closes from category grid."""

    def test_escape_closes_from_categories(self, preview_html: str) -> None:
        """Preview HTML contains Escape and closeBrowser."""
        assert "Escape" in preview_html
        assert "closeBrowser" in preview_html

    def test_escape_goes_back_from_generators(
        self, preview_html: str
    ) -> None:
        """Preview HTML contains browserGoBack and browsing_generators_in_category."""
        assert "browserGoBack" in preview_html
        assert "browsing_generators_in_category" in preview_html


class TestBackspaceNavigation:
    """Backspace returns from category detail to the category grid."""

    def test_backspace_goes_back(self, preview_html: str) -> None:
        """Preview HTML contains Backspace and browserGoBack."""
        assert "Backspace" in preview_html
        assert "browserGoBack" in preview_html

    def test_backspace_only_from_generators(self, preview_html: str) -> None:
        """Preview HTML contains browsing_generators_in_category."""
        assert "browsing_generators_in_category" in preview_html


class TestSearchInputBypass:
    """Keyboard navigation is disabled while the search input has focus."""

    def test_search_focus_check(self, preview_html: str) -> None:
        """Keyboard shortcuts check whether the search input is the active element."""
        assert "document.activeElement === browserSearch" in preview_html

    def test_backspace_skips_when_search_focused(
        self, preview_html: str
    ) -> None:
        """Preview HTML contains document.activeElement !== browserSearch."""
        assert "document.activeElement !== browserSearch" in preview_html


class TestFocusIndicator:
    """The focus indicator appears on the highlighted card."""

    def test_focus_class_in_css(self, preview_html: str) -> None:
        """Preview HTML contains browser-focused and box-shadow."""
        assert "browser-focused" in preview_html
        assert "box-shadow" in preview_html

    def test_focus_class_applied_by_js(self, preview_html: str) -> None:
        """JS adds/removes browser-focused class on cards."""
        assert "classList.add('browser-focused')" in preview_html
        assert "classList.remove('browser-focused')" in preview_html

    def test_focus_state_tracked(self, preview_html: str) -> None:
        """Preview HTML contains browserFocusedIndex."""
        assert "browserFocusedIndex" in preview_html

    def test_focus_scrolls_into_view(self, preview_html: str) -> None:
        """Preview HTML contains scrollIntoView."""
        assert "scrollIntoView" in preview_html
