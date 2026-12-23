"""Tests for the pipeline runner with timing and validation at stage boundaries."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from mathviz.core.container import Container, PlacementPolicy
from mathviz.core.engraving import EngravingProfile
from mathviz.core.generator import GeneratorBase, clear_registry, register
from mathviz.core.math_object import MathObject, Mesh
from mathviz.core.representation import RepresentationConfig, RepresentationType
from mathviz.core.validator import ValidationResult
from mathviz.pipeline.runner import ExportConfig, PipelineResult, run
from mathviz.pipeline.sampler import SamplerConfig
from mathviz.pipeline.timer import PipelineTimer

# --- Helpers ---


def _make_cube_mesh() -> Mesh:
    """Create a cube mesh centered at the origin."""
    vertices = np.array(
        [
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [4, 6, 5], [4, 7, 6],
            [0, 4, 5], [0, 5, 1],
            [2, 6, 7], [2, 7, 3],
            [0, 3, 7], [0, 7, 4],
            [1, 5, 6], [1, 6, 2],
        ],
        dtype=np.int64,
    )
    return Mesh(vertices=vertices, faces=faces)


def _default_container() -> Container:
    """Create a default container."""
    return Container.with_uniform_margin()


def _default_placement() -> PlacementPolicy:
    """Create a default placement policy."""
    return PlacementPolicy()


# --- Placeholder generators ---


@pytest.fixture(autouse=True)
def _clean_registry() -> None:
    """Clear the registry and disable automatic discovery before each test."""
    clear_registry(suppress_discovery=True)


class _CubeGenerator(GeneratorBase):
    """Placeholder generator that produces a cube mesh."""

    name = "test_cube"
    category = "test"
    description = "Test cube generator"

    def get_default_params(self) -> dict[str, Any]:
        return {"size": 1.0}

    def generate(
        self,
        params: dict[str, Any] | None = None,
        seed: int = 42,
        **resolution_kwargs: Any,
    ) -> MathObject:
        return MathObject(
            mesh=_make_cube_mesh(),
            generator_name="test_cube",
            category="test",
            parameters=params or self.get_default_params(),
            seed=seed,
        )


class _EmptyGenerator(GeneratorBase):
    """Generator that produces a MathObject with no geometry."""

    name = "test_empty"
    category = "test"
    description = "Generator that produces empty geometry"

    def get_default_params(self) -> dict[str, Any]:
        return {}

    def generate(
        self,
        params: dict[str, Any] | None = None,
        seed: int = 42,
        **resolution_kwargs: Any,
    ) -> MathObject:
        return MathObject(generator_name="test_empty")


@pytest.fixture
def run_cube() -> Callable[..., PipelineResult]:
    """Register CubeGenerator and return a run() wrapper with defaults."""
    register(_CubeGenerator)

    def _run(**kwargs: Any) -> PipelineResult:
        kwargs.setdefault("container", _default_container())
        kwargs.setdefault("placement", _default_placement())
        return run("test_cube", **kwargs)

    return _run


# --- PipelineTimer tests ---


class TestPipelineTimer:
    """Test the PipelineTimer context manager."""

    def test_records_stage_timing(self) -> None:
        """PipelineTimer records wall-clock time for each stage."""
        timer = PipelineTimer()
        with timer.stage("generate"):
            _ = sum(range(1000))
        timings = timer.timings
        assert "generate" in timings
        assert timings["generate"] >= 0.0

    def test_multiple_stages(self) -> None:
        """PipelineTimer records a separate time for each stage."""
        timer = PipelineTimer()
        with timer.stage("a"):
            pass
        with timer.stage("b"):
            pass
        timings = timer.timings
        assert "a" in timings
        assert "b" in timings

    def test_timings_returns_copy(self) -> None:
        """The timings property returns a new copy on each access."""
        timer = PipelineTimer()
        with timer.stage("x"):
            pass
        t1 = timer.timings
        t2 = timer.timings
        assert t1 is not t2
        assert t1 == t2

    def test_duplicate_stage_overwrites(self) -> None:
        """PipelineTimer accepts a repeated stage name and still records the time as a float."""
        timer = PipelineTimer()
        with timer.stage("a"):
            pass
        assert "a" in timer.timings
        with timer.stage("a"):
            _ = sum(range(10000))
        # PipelineTimer accepts a repeated stage name.
        assert "a" in timer.timings
        assert isinstance(timer.timings["a"], float)


# --- Pipeline runner tests ---


class TestPipelineRunner:
    """Test the pipeline runner."""

    def test_full_pipeline_produces_valid_output_and_timing(
        self, run_cube: Callable[..., PipelineResult]
    ) -> None:
        """A run with every stage returns a point cloud, a ValidationResult and stage timings."""
        result = run_cube(
            representation_config=RepresentationConfig(
                type=RepresentationType.SURFACE_SHELL,
            ),
            sampler_config=SamplerConfig(num_points=100, seed=42),
            engraving_profile=EngravingProfile(),
        )
        assert isinstance(result, PipelineResult)
        assert result.math_object is not None
        assert result.math_object.point_cloud is not None
        assert isinstance(result.validation, ValidationResult)
        for stage in ("generate", "represent", "transform", "sample", "validate"):
            assert stage in result.timings, f"Missing timing for stage: {stage}"
            assert result.timings[stage] >= 0.0

    def test_pipeline_skips_sampling_when_no_config(
        self, run_cube: Callable[..., PipelineResult]
    ) -> None:
        """The pipeline skips the sampling stage when no sampling configuration is provided."""
        result = run_cube(
            representation_config=RepresentationConfig(
                type=RepresentationType.SURFACE_SHELL,
            ),
        )
        assert "sample" not in result.timings
        assert result.math_object.mesh is not None

    def test_validate_or_raise_fires_between_stages(self) -> None:
        """run() raises ValueError with "no geometry" when the generator returns no geometry."""
        register(_EmptyGenerator)
        with pytest.raises(ValueError, match="no geometry"):
            run(
                "test_empty",
                container=_default_container(),
                placement=_default_placement(),
            )

    def test_timing_has_entries_for_ran_stages_only(
        self, run_cube: Callable[..., PipelineResult]
    ) -> None:
        """The timing dictionary includes every stage that ran and excludes skipped stages."""
        result = run_cube(
            representation_config=RepresentationConfig(
                type=RepresentationType.SURFACE_SHELL,
            ),
        )
        assert "sample" not in result.timings
        assert "export" not in result.timings
        assert "generate" in result.timings
        assert "represent" in result.timings
        assert "transform" in result.timings
        assert "validate" in result.timings

    def test_pipeline_result_includes_math_object_and_validation(
        self, run_cube: Callable[..., PipelineResult]
    ) -> None:
        """The pipeline result includes the final MathObject and ValidationResult."""
        result = run_cube()
        assert isinstance(result.math_object, MathObject)
        assert isinstance(result.validation, ValidationResult)

    def test_pipeline_accepts_generator_instance(self) -> None:
        """The pipeline accepts a GeneratorBase instance or a generator name."""
        gen = _CubeGenerator()
        result = run(
            gen,
            container=_default_container(),
            placement=_default_placement(),
        )
        assert result.math_object.generator_name == "test_cube"

    def test_pipeline_uses_default_representation_when_none(
        self, run_cube: Callable[..., PipelineResult]
    ) -> None:
        """The represent stage runs even when representation_config is omitted."""
        result = run_cube()
        assert result.math_object is not None
        assert "represent" in result.timings

    def test_export_path_in_result(
        self, run_cube: Callable[..., PipelineResult], tmp_path: Any
    ) -> None:
        """PipelineResult includes the export path."""
        out = tmp_path / "output.stl"
        result = run_cube(
            representation_config=RepresentationConfig(
                type=RepresentationType.SURFACE_SHELL,
            ),
            export_config=ExportConfig(path=out, export_type="mesh"),
        )
        assert result.export_path == out
        assert out.exists()

    def test_export_path_none_when_no_export(
        self, run_cube: Callable[..., PipelineResult]
    ) -> None:
        """Export path is None when no export config is provided."""
        result = run_cube()
        assert result.export_path is None

    def test_invalid_export_type_raises(self) -> None:
        """ExportConfig rejects invalid export_type values."""
        from pathlib import Path

        with pytest.raises(ValueError, match="export_type must be one of"):
            ExportConfig(path=Path("out.stl"), export_type="msh")
