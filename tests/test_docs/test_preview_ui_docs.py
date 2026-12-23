"""Tests for the completeness of the preview UI documentation."""

import re

import pytest

from tests.test_docs.conftest import DOCS_DIR, README_PATH, read_text

PREVIEW_UI_DOC = DOCS_DIR / "preview-ui.md"

# preview-ui.md must mention each of these UI features.
REQUIRED_FEATURES = [
    "generator browser",
    "cmd+k",
    "category",
    "search",
    "thumbnail",
    "parameters panel",
    "auto-apply",
    "randomize",
    "dice",
    "enter to apply",
    "resolution",
    "container panel",
    "uniform margin",
    "collapsible",
    "point cloud",
    "shaded mesh",
    "wireframe",
    "crystal preview",
    "color map",
    "camera controls",
    "orbit",
    "pan",
    "zoom",
    "render lock",
    "full lock",
    "reset view",
    "bounding box",
    "axes",
    "light background",
    "stretch",
    "density slider",
    "turntable",
    "auto-rotate",
    "gif",
    "webm",
    "compare mode",
    "2x2",
    "3x3",
    "per-panel",
    "save",
    "load",
    "snapshot",
    "gallery",
    "disk cache",
    "cache indicator",
    "force regenerate",
    "keyboard shortcuts",
    "screenshot",
]

# src/mathviz/static/index.html handles these keyboard shortcuts.
# Each string must appear in preview-ui.md.
CODE_KEYBOARD_SHORTCUTS = [
    "cmd+k",
    "ctrl+k",
    "home",
    "escape",
    "backspace",
    "arrow",
    "enter",
    "r",
]


class TestPreviewUiDocExists:
    """Tests that preview-ui.md exists and is valid."""

    def test_doc_exists(self) -> None:
        """docs/preview-ui.md exists."""
        assert PREVIEW_UI_DOC.is_file(), "docs/preview-ui.md not found"

    def test_doc_not_empty(self) -> None:
        """docs/preview-ui.md has substantial content."""
        content = read_text(PREVIEW_UI_DOC)
        assert len(content.strip()) > 1000, "docs/preview-ui.md is too short"

    def test_doc_starts_with_heading(self) -> None:
        """docs/preview-ui.md starts with a level-1 heading."""
        content = read_text(PREVIEW_UI_DOC)
        first_line = content.strip().split("\n")[0]
        assert first_line.startswith("# "), (
            "docs/preview-ui.md does not start with a level-1 heading"
        )

    def test_no_empty_headings(self) -> None:
        """Every heading in preview-ui.md contains text."""
        content = read_text(PREVIEW_UI_DOC)
        for i, line in enumerate(content.split("\n"), 1):
            if re.match(r"^#{1,6}\s*$", line):
                pytest.fail(
                    f"docs/preview-ui.md:{i} has empty heading: {line!r}"
                )


class TestPreviewUiFeatureCoverage:
    """Tests that preview-ui.md covers all documented features."""

    @pytest.mark.parametrize("feature", REQUIRED_FEATURES)
    def test_feature_documented(self, feature: str) -> None:
        """preview-ui.md mentions each required UI feature."""
        content = read_text(PREVIEW_UI_DOC).lower()
        assert feature.lower() in content, (
            f"UI feature '{feature}' not found in docs/preview-ui.md"
        )


class TestKeyboardShortcutCoverage:
    """preview-ui.md contains every string in CODE_KEYBOARD_SHORTCUTS."""

    @pytest.mark.parametrize("shortcut", CODE_KEYBOARD_SHORTCUTS)
    def test_shortcut_documented(self, shortcut: str) -> None:
        """Each shortcut string appears in preview-ui.md regardless of case."""
        content = read_text(PREVIEW_UI_DOC).lower()
        assert shortcut.lower() in content, (
            f"Keyboard shortcut '{shortcut}' not found in docs/preview-ui.md"
        )

    def test_shortcut_section_exists(self) -> None:
        """preview-ui.md has a section for keyboard shortcuts."""
        content = read_text(PREVIEW_UI_DOC)
        assert "## Keyboard Shortcuts" in content, (
            "docs/preview-ui.md missing '## Keyboard Shortcuts' section"
        )

    def test_shortcut_table_has_entries(self) -> None:
        """At least 8 table data rows follow "## Keyboard Shortcuts"."""
        content = read_text(PREVIEW_UI_DOC)
        shortcuts_section = content.split("## Keyboard Shortcuts")[-1]
        table_rows = [
            line for line in shortcuts_section.split("\n")
            if line.strip().startswith("|") and "---" not in line
        ]
        # The first table row is the header.
        data_rows = len(table_rows) - 1
        assert data_rows >= 8, (
            f"Keyboard shortcuts table has only {data_rows} entries, "
            f"expected at least 8"
        )


class TestReadmeLinksToPreviewUi:
    """Tests that README links to preview-ui.md."""

    def test_readme_links_to_preview_ui(self) -> None:
        """README.md contains a link to docs/preview-ui.md."""
        content = read_text(README_PATH)
        assert "docs/preview-ui.md" in content, (
            "README.md does not link to docs/preview-ui.md"
        )
