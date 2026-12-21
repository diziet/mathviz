"""Tests that README.md, docs/preview.md and docs/pipeline.md cover their required topics,
and that the docs have no empty headings or dead links.
"""

import re
from urllib.parse import urlsplit

import pytest

from tests.test_docs.conftest import DOCS_DIR, README_PATH, read_text

# UI features that must appear in preview.md
PREVIEW_UI_FEATURES = [
    "generator switcher",
    "container",
    "parameter editor",
    "shaded",
    "wireframe",
    "point cloud",
    "lock camera",
    "auto-apply",
    "reset view",
    "save",
    "load",
    "snapshot",
    "comparison mode",
    "2×2",
    "3×3",
    "keyboard shortcuts",
]

# Pipeline stages that must appear in pipeline.md
PIPELINE_STAGES = [
    "generate",
    "represent",
    "transform",
    "sample",
    "validate",
    "export",
]


class TestReadmeCompleteness:
    """README contains the words that mark its required sections."""

    def test_readme_has_install_section(self) -> None:
        """README contains the word "install" (any case)."""
        content = read_text(README_PATH).lower()
        assert "install" in content, "README.md missing install section"

    def test_readme_has_run_section(self) -> None:
        """README contains "quickstart" or "run" (any case)."""
        content = read_text(README_PATH).lower()
        assert "quickstart" in content or "run" in content, (
            "README.md missing run/quickstart section"
        )

    def test_readme_has_test_section(self) -> None:
        """README contains "testing" or "pytest" (any case)."""
        content = read_text(README_PATH).lower()
        assert "testing" in content or "pytest" in content, (
            "README.md missing test section"
        )

    def test_readme_has_render_extras(self) -> None:
        """README mentions the [render] extras for installation."""
        content = read_text(README_PATH)
        assert "[render]" in content, (
            "README.md does not mention [render] extras"
        )


class TestPreviewDocCompleteness:
    """docs/preview.md covers all UI features."""

    def test_preview_doc_exists(self) -> None:
        """docs/preview.md exists."""
        path = DOCS_DIR / "preview.md"
        assert path.is_file(), "docs/preview.md not found"

    @pytest.mark.parametrize("feature", PREVIEW_UI_FEATURES)
    def test_preview_covers_feature(self, feature: str) -> None:
        """Each UI feature is mentioned in preview.md."""
        content = read_text(DOCS_DIR / "preview.md").lower()
        assert feature.lower() in content, (
            f"UI feature '{feature}' not found in docs/preview.md"
        )


class TestPipelineDocCompleteness:
    """docs/pipeline.md covers all pipeline stages."""

    def test_pipeline_doc_exists(self) -> None:
        """docs/pipeline.md exists."""
        path = DOCS_DIR / "pipeline.md"
        assert path.is_file(), "docs/pipeline.md not found"

    @pytest.mark.parametrize("stage", PIPELINE_STAGES)
    def test_pipeline_covers_stage(self, stage: str) -> None:
        """Each pipeline stage is documented."""
        content = read_text(DOCS_DIR / "pipeline.md").lower()
        assert stage in content, (
            f"Pipeline stage '{stage}' not found in docs/pipeline.md"
        )


class TestMarkdownValidity:
    """No doc file has an empty heading."""

    @pytest.mark.parametrize(
        "filename",
        sorted(p.name for p in (DOCS_DIR).glob("*.md"))
        if DOCS_DIR.is_dir()
        else [],
    )
    def test_no_broken_headers(self, filename: str) -> None:
        """No empty headings (# with no text) in any doc file."""
        path = DOCS_DIR / filename
        content = read_text(path)
        for i, line in enumerate(content.split("\n"), 1):
            if re.match(r"^#{1,6}\s*$", line):
                pytest.fail(
                    f"docs/{filename}:{i} has empty heading: {line!r}"
                )


class TestCrossDocLinks:
    """No dead links between documentation files."""

    def _extract_md_links(self, content: str) -> list[str]:
        """Check web addresses and return the Markdown targets to verify on disk."""
        local = []
        targets = re.findall(r"\[[^\]]*\]\(([^)]*?\.md(?:#[^)]*)?)\)", content)
        for target in targets:
            url = urlsplit(target)
            if url.scheme in {"http", "https"}:
                assert url.hostname and not any(c.isspace() for c in target), (
                    f"Invalid web link: {target}"
                )
            else:
                local.append(target)
        return local

    def test_checks_local_links_beside_an_external_guide(self) -> None:
        """An external Markdown URL must not hide a local link on the same line."""
        text = "[Guide](https://example.org/docs/guide.md) [Local](missing.md#section)"
        assert self._extract_md_links(text) == ["missing.md#section"]

    def test_local_link_after_a_web_page(self) -> None:
        """A URL without a Markdown suffix ends at its own closing parenthesis."""
        text = "[Site](https://example.org) [Local](missing.md)"
        assert self._extract_md_links(text) == ["missing.md"]

    def test_rejects_a_web_link_without_a_host(self) -> None:
        """A malformed web address must fail the check."""
        with pytest.raises(AssertionError, match="Invalid web link"):
            self._extract_md_links("[Guide](https:///guide.md)")

    def test_no_dead_links_in_docs(self) -> None:
        """Every local Markdown link in docs/ points to an existing file."""
        if not DOCS_DIR.is_dir():
            pytest.skip("docs/ directory not found")

        for doc_path in sorted(DOCS_DIR.glob("*.md")):
            content = read_text(doc_path)
            links = self._extract_md_links(content)
            for link in links:
                file_part = link.split("#")[0]
                if not file_part:
                    continue
                target = DOCS_DIR / file_part
                assert target.is_file(), (
                    f"docs/{doc_path.name} links to '{link}' "
                    f"but {target} does not exist"
                )

    def test_no_dead_links_in_readme(self) -> None:
        """Every local Markdown link in README.md points to an existing file."""
        content = read_text(README_PATH)
        links = self._extract_md_links(content)
        root = README_PATH.parent
        for link in links:
            file_part = link.split("#")[0]
            if not file_part:
                continue
            target = root / file_part
            assert target.is_file(), (
                f"README.md links to '{link}' but {target} does not exist"
            )
