"""End-to-end tests compare regenerated output with reference files.

Each test runs a generator with the same seed and low resolution used
to create the reference fixtures. It compares the vertex or point count,
bounding box, and metadata fields with the stored reference.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from fixtures.specs import FIXTURE_SPECS, SEED
from mathviz.core.container import Container, PlacementPolicy
from mathviz.core.generator import clear_registry, register
from mathviz.generators.attractors.lorenz import LorenzGenerator
from mathviz.generators.curves.lissajous_curve import LissajousCurveGenerator
from mathviz.generators.fractals.mandelbulb import MandelbulbGenerator
from mathviz.generators.implicit.gyroid import GyroidGenerator
from mathviz.generators.knots.torus_knot import TorusKnotGenerator
from mathviz.generators.number_theory.ulam_spiral import UlamSpiralGenerator
from mathviz.generators.parametric.torus import TorusGenerator
from mathviz.pipeline.runner import run

_GENERATOR_CLASSES = [
    TorusGenerator,
    GyroidGenerator,
    LorenzGenerator,
    MandelbulbGenerator,
    TorusKnotGenerator,
    UlamSpiralGenerator,
    LissajousCurveGenerator,
]

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
REFERENCE_SUMMARY_PATH = FIXTURES_DIR / "reference_summary.json"
VERTEX_COUNT_TOLERANCE = 0.01  # ±1%
BOUNDING_BOX_EPSILON = 1e-6

# The Lorenz fixture integrates a chaotic system over t = 0..100. SciPy's DOP853
# steps call NumPy's BLAS, so the bounding box depends on the BLAS build.
_LORENZ_BBOX_XFAIL_REASON = (
    "Open question: regenerate the lorenz reference, or change the lorenz fixture so its "
    "bounding box does not depend on BLAS rounding. Measured 2026-09-23: min_corner[0] is "
    "15.6719 with Accelerate on macOS 26.5.2 and 16.0141 with OpenBLAS. The reference, "
    "16.1964, was generated 2026-03-15, when the Studio ran macOS 26.3. That the older "
    "Accelerate produced it is not verified."
)

# Skip the entire module if the reference fixtures have not been generated.
if not REFERENCE_SUMMARY_PATH.exists():
    pytest.skip(
        "reference fixtures not generated — run fixtures/generate_fixtures.py first",
        allow_module_level=True,
    )

REFERENCE: dict[str, Any] = json.loads(
    REFERENCE_SUMMARY_PATH.read_text(encoding="utf-8")
)


@pytest.fixture(autouse=True)
def _ensure_full_registry():
    """Re-register all needed generators before each test."""
    clear_registry(suppress_discovery=True)
    for gen_cls in _GENERATOR_CLASSES:
        register(gen_cls)
    yield
    clear_registry(suppress_discovery=True)


def _run_generator(name: str, seed: int = SEED) -> Any:
    """Run a generator through the pipeline and return the PipelineResult."""
    spec = FIXTURE_SPECS[name]
    return run(
        generator=name,
        seed=seed,
        resolution_kwargs=spec["resolution_kwargs"],
        container=Container.with_uniform_margin(),
        placement=PlacementPolicy(),
        representation_config=spec.get("representation"),
    )


# The module caches each generator's result so all tests share one run.
_RESULT_CACHE: dict[str, Any] = {}


def _get_cached_result(name: str) -> Any:
    """Return the cached pipeline result. Run the generator on first access."""
    if name not in _RESULT_CACHE:
        _RESULT_CACHE[name] = _run_generator(name)
    return _RESULT_CACHE[name]


def _get_geometry_count(result: Any) -> int:
    """Return vertex count (mesh) or point count (point cloud) from result."""
    obj = result.math_object
    if obj.mesh is not None:
        return len(obj.mesh.vertices)
    if obj.point_cloud is not None:
        return len(obj.point_cloud.points)
    raise ValueError(f"No geometry in result for {obj.generator_name}")


def _get_ref_count(ref: dict) -> int:
    """Return vertex_count or point_count from the reference."""
    if "vertex_count" in ref:
        return ref["vertex_count"]
    return ref["point_count"]


@pytest.fixture(params=list(FIXTURE_SPECS.keys()))
def generator_name(request: pytest.FixtureRequest) -> str:
    """Parametrize over all fixture generators."""
    return request.param


class TestFixtureVertexCount:
    """Check the regenerated vertex or point count against the reference count."""

    def test_count_within_tolerance(self, generator_name: str) -> None:
        """The regenerated vertex or point count is within ±1% of the reference count."""
        ref = REFERENCE[generator_name]
        result = _get_cached_result(generator_name)
        actual_count = _get_geometry_count(result)
        expected_count = _get_ref_count(ref)

        tolerance = max(1, int(expected_count * VERTEX_COUNT_TOLERANCE))
        assert abs(actual_count - expected_count) <= tolerance, (
            f"{generator_name}: count {actual_count} differs from "
            f"reference {expected_count} by more than ±{tolerance}"
        )


class TestFixtureBoundingBox:
    """Check that regenerated bounding boxes match the reference boxes within epsilon."""

    def test_bounding_box_within_epsilon(
        self, generator_name: str, request: pytest.FixtureRequest
    ) -> None:
        """The regenerated bounding box matches the reference box within ε."""
        if generator_name == "lorenz":
            request.applymarker(
                pytest.mark.xfail(reason=_LORENZ_BBOX_XFAIL_REASON, strict=False)
            )
        ref = REFERENCE[generator_name]
        result = _get_cached_result(generator_name)
        obj = result.math_object

        assert obj.bounding_box is not None, (
            f"{generator_name}: regenerated object has no bounding_box"
        )

        ref_bbox = ref["bounding_box"]
        ref_min = ref_bbox["min_corner"]
        ref_max = ref_bbox["max_corner"]
        actual_min = list(obj.bounding_box.min_corner)
        actual_max = list(obj.bounding_box.max_corner)

        for axis in range(3):
            assert abs(actual_min[axis] - ref_min[axis]) < BOUNDING_BOX_EPSILON, (
                f"{generator_name}: min_corner[{axis}] = {actual_min[axis]}, "
                f"reference = {ref_min[axis]}"
            )
            assert abs(actual_max[axis] - ref_max[axis]) < BOUNDING_BOX_EPSILON, (
                f"{generator_name}: max_corner[{axis}] = {actual_max[axis]}, "
                f"reference = {ref_max[axis]}"
            )


class TestFixtureMetadata:
    """Verify metadata fields match exactly across regenerations."""

    def test_generator_name_matches(self, generator_name: str) -> None:
        """The regenerated generator_name matches the reference value exactly."""
        ref = REFERENCE[generator_name]
        result = _get_cached_result(generator_name)
        assert result.math_object.generator_name == ref["generator_name"]

    def test_seed_matches(self, generator_name: str) -> None:
        """The regenerated seed matches the reference seed exactly."""
        ref = REFERENCE[generator_name]
        result = _get_cached_result(generator_name)
        assert result.math_object.seed == ref["seed"]


class TestFixtureSanity:
    """With a different seed, lorenz produces a different bounding box from the reference."""

    def test_wrong_seed_produces_mismatch(self) -> None:
        """With seed 99, Lorenz produces a min_corner that differs from the reference value.

        The lorenz generator uses seed to perturb the initial condition.
        LorenzGenerator.generate calls rng.normal(scale=1e-3, size=3).
        Different seeds therefore produce divergent trajectories and
        different bounding boxes.
        """
        ref = REFERENCE["lorenz"]
        result_wrong_seed = _run_generator("lorenz", seed=99)
        obj = result_wrong_seed.math_object

        ref_bbox = ref["bounding_box"]
        actual_min = list(obj.bounding_box.min_corner)
        ref_min = ref_bbox["min_corner"]

        has_mismatch = any(
            abs(actual_min[i] - ref_min[i]) > BOUNDING_BOX_EPSILON
            for i in range(3)
        )
        assert has_mismatch, (
            "Expected bounding box mismatch with wrong seed, but got match"
        )
