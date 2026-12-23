"""Tests for the grid manifest and grid block models."""

from pathlib import Path

import pytest

from mathviz.core.grid import BlockStatus, GridBlock, GridManifest


class TestGridBlock:
    """Tests for the GridBlock model."""

    def test_default_block_is_empty(self) -> None:
        """A new block defaults to EMPTY status with no preset."""
        block = GridBlock(row=0, col=0)
        assert block.status == BlockStatus.EMPTY
        assert block.preset is None
        assert block.config_path is None

    def test_block_with_preset(self) -> None:
        """A block can be created with a preset and config."""
        block = GridBlock(
            row=1, col=2, preset="lorenz", config_path="configs/a.toml",
            status=BlockStatus.ASSIGNED,
        )
        assert block.preset == "lorenz"
        assert block.config_path == "configs/a.toml"
        assert block.status == BlockStatus.ASSIGNED


class TestGridManifestAssign:
    """Tests for assigning blocks and retrieving them."""

    def test_assign_and_retrieve(self) -> None:
        """After assign(1, 2, "lorenz", config_path="my.toml"), get_block(1, 2) returns a block
        with preset "lorenz", config_path "my.toml", and status ASSIGNED."""
        manifest = GridManifest.create(4, 4)
        manifest.assign(1, 2, "lorenz", config_path="my.toml")
        block = manifest.get_block(1, 2)
        assert block.preset == "lorenz"
        assert block.config_path == "my.toml"
        assert block.status == BlockStatus.ASSIGNED

    def test_unassigned_block_is_empty(self) -> None:
        """Getting an unassigned position returns an empty block."""
        manifest = GridManifest.create(4, 4)
        block = manifest.get_block(0, 0)
        assert block.status == BlockStatus.EMPTY
        assert block.preset is None

    def test_assign_overwrites_previous(self) -> None:
        """Assigning a new preset to an assigned position replaces the previous preset."""
        manifest = GridManifest.create(4, 4)
        manifest.assign(0, 0, "lorenz")
        manifest.assign(0, 0, "torus")
        block = manifest.get_block(0, 0)
        assert block.preset == "torus"

    def test_out_of_bounds_raises(self) -> None:
        """assign raises ValueError if the position is out of bounds."""
        manifest = GridManifest.create(4, 4)
        with pytest.raises(ValueError, match="out of bounds"):
            manifest.assign(5, 0, "lorenz")

    def test_negative_position_raises(self) -> None:
        """Assigning to a negative position raises an error."""
        manifest = GridManifest.create(4, 4)
        with pytest.raises(ValueError, match="out of bounds"):
            manifest.assign(-1, 0, "lorenz")

    def test_out_of_bounds_get_raises(self) -> None:
        """Getting an out-of-bounds position raises an error."""
        manifest = GridManifest.create(4, 4)
        with pytest.raises(ValueError, match="out of bounds"):
            manifest.get_block(4, 0)


class TestGridSummary:
    """Tests for grid summary counts."""

    def test_summary_all_empty(self) -> None:
        """For an empty grid, summary() counts every block as empty."""
        manifest = GridManifest.create(3, 3)
        counts = manifest.summary()
        assert counts["empty"] == 9
        assert counts["assigned"] == 0
        assert counts["exported"] == 0

    def test_summary_counts_statuses_correctly(self) -> None:
        """summary() counts blocks by status and treats unassigned blocks as empty."""
        manifest = GridManifest.create(3, 3)
        manifest.assign(0, 0, "lorenz")
        manifest.assign(0, 1, "torus")
        manifest.set_status(0, 0, BlockStatus.EXPORTED)
        counts = manifest.summary()
        assert counts["empty"] == 7
        assert counts["assigned"] == 1
        assert counts["exported"] == 1

    def test_summary_with_error_status(self) -> None:
        """Summary includes error counts."""
        manifest = GridManifest.create(2, 2)
        manifest.assign(0, 0, "lorenz")
        manifest.set_status(0, 0, BlockStatus.ERROR)
        counts = manifest.summary()
        assert counts["error"] == 1
        assert counts["empty"] == 3


class TestGridNeighbors:
    """Tests for neighbor lookup."""

    def test_corner_returns_3_neighbors(self) -> None:
        """neighbors returns exactly 3 neighbors for a corner position."""
        manifest = GridManifest.create(4, 4)
        nbrs = manifest.neighbors(0, 0)
        assert len(nbrs) == 3
        positions = {(b.row, b.col) for b in nbrs}
        assert positions == {(0, 1), (1, 0), (1, 1)}

    def test_bottom_right_corner_returns_3(self) -> None:
        """neighbors returns 3 neighbors for the bottom-right corner."""
        manifest = GridManifest.create(4, 4)
        nbrs = manifest.neighbors(3, 3)
        assert len(nbrs) == 3
        positions = {(b.row, b.col) for b in nbrs}
        assert positions == {(2, 2), (2, 3), (3, 2)}

    def test_edge_returns_5_neighbors(self) -> None:
        """neighbors returns 5 neighbors for an edge position that is not a corner."""
        manifest = GridManifest.create(4, 4)
        nbrs = manifest.neighbors(0, 1)
        assert len(nbrs) == 5

    def test_center_returns_8_neighbors(self) -> None:
        """neighbors returns all 8 neighbors for a center position."""
        manifest = GridManifest.create(4, 4)
        nbrs = manifest.neighbors(2, 2)
        assert len(nbrs) == 8

    def test_neighbors_out_of_bounds_raises(self) -> None:
        """neighbors raises ValueError if the position is out of bounds."""
        manifest = GridManifest.create(4, 4)
        with pytest.raises(ValueError, match="out of bounds"):
            manifest.neighbors(4, 4)


class TestGridDimensions:
    """Tests for grids of different dimensions, including non-square grids."""

    def test_non_square_grid(self) -> None:
        """An 8x12 grid accepts presets at all four corners and counts the rest as empty."""
        manifest = GridManifest.create(8, 12)
        assert manifest.rows == 8
        assert manifest.cols == 12
        # Can assign to all corners
        manifest.assign(0, 0, "a")
        manifest.assign(0, 11, "b")
        manifest.assign(7, 0, "c")
        manifest.assign(7, 11, "d")
        assert manifest.get_block(7, 11).preset == "d"
        counts = manifest.summary()
        assert counts["assigned"] == 4
        assert counts["empty"] == 92

    def test_single_cell_grid(self) -> None:
        """The only block in a 1x1 grid accepts a preset and has no neighbors."""
        manifest = GridManifest.create(1, 1)
        manifest.assign(0, 0, "lorenz")
        assert manifest.get_block(0, 0).preset == "lorenz"
        nbrs = manifest.neighbors(0, 0)
        assert len(nbrs) == 0

    def test_wide_grid(self) -> None:
        """In a 1xN grid, a block can have neighbors only to its left or right."""
        manifest = GridManifest.create(1, 5)
        nbrs = manifest.neighbors(0, 2)
        assert len(nbrs) == 2
        positions = {(b.row, b.col) for b in nbrs}
        assert positions == {(0, 1), (0, 3)}

    def test_zero_dimension_raises(self) -> None:
        """GridManifest.create raises ValueError if the grid has zero rows."""
        with pytest.raises(ValueError, match="must be >= 1"):
            GridManifest.create(0, 4)

    def test_negative_dimension_raises(self) -> None:
        """GridManifest.create raises ValueError if the row count is negative."""
        with pytest.raises(ValueError, match="must be >= 1"):
            GridManifest.create(-1, 4)


class TestGridPersistence:
    """Tests for saving and loading grid manifests."""

    def test_save_and_load_roundtrip(self, tmp_path: Path) -> None:
        """Saving and loading a manifest preserves data."""
        manifest_path = tmp_path / "grid.toml"
        manifest = GridManifest.create(4, 4, manifest_path)
        manifest.assign(0, 0, "lorenz", config_path="a.toml")
        manifest.assign(1, 2, "torus")
        manifest.set_status(0, 0, BlockStatus.EXPORTED)
        manifest.save()

        loaded = GridManifest.load(manifest_path)
        assert loaded.rows == 4
        assert loaded.cols == 4
        b00 = loaded.get_block(0, 0)
        assert b00.preset == "lorenz"
        assert b00.config_path == "a.toml"
        assert b00.status == BlockStatus.EXPORTED
        b12 = loaded.get_block(1, 2)
        assert b12.preset == "torus"
        assert b12.status == BlockStatus.ASSIGNED

    def test_status_transition_updates_disk(self, tmp_path: Path) -> None:
        """After set_status and save, a reload shows the new status, EXPORTED then ERROR."""
        manifest_path = tmp_path / "grid.toml"
        manifest = GridManifest.create(2, 2, manifest_path)
        manifest.assign(0, 0, "lorenz")
        manifest.save()

        manifest.set_status(0, 0, BlockStatus.EXPORTED)
        manifest.save()

        loaded = GridManifest.load(manifest_path)
        assert loaded.get_block(0, 0).status == BlockStatus.EXPORTED

        loaded.set_status(0, 0, BlockStatus.ERROR)
        loaded.save()

        reloaded = GridManifest.load(manifest_path)
        assert reloaded.get_block(0, 0).status == BlockStatus.ERROR

    def test_load_nonexistent_raises(self, tmp_path: Path) -> None:
        """Loading a nonexistent manifest raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            GridManifest.load(tmp_path / "nope.toml")

    def test_empty_grid_save_load(self, tmp_path: Path) -> None:
        """An empty grid keeps its dimensions and has no blocks after save and load."""
        manifest_path = tmp_path / "grid.toml"
        manifest = GridManifest.create(3, 5, manifest_path)
        manifest.save()

        loaded = GridManifest.load(manifest_path)
        assert loaded.rows == 3
        assert loaded.cols == 5
        assert len(loaded.blocks) == 0


class TestGridToDict:
    """Tests for JSON serialization."""

    def test_to_dict_structure(self) -> None:
        """to_dict returns expected structure."""
        manifest = GridManifest.create(2, 2)
        manifest.assign(0, 0, "lorenz")
        d = manifest.to_dict()
        assert d["rows"] == 2
        assert d["cols"] == 2
        assert "0,0" in d["blocks"]
        assert d["blocks"]["0,0"]["preset"] == "lorenz"
        assert d["blocks"]["0,0"]["status"] == "assigned"
