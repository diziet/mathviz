"""Full-pipeline smoke test for every registered generator."""

import numpy as np
import pytest

from mathviz.core import (
    CoordSpace,
    list_generators,
)
from mathviz.core.container import Container, PlacementPolicy
from mathviz.pipeline.runner import run


def _generator_names() -> list[str]:
    """Discover all registered generator names for parametrization."""
    return [meta.name for meta in list_generators()]


class _AccessTrackingDict(dict):
    """Dict subclass that records which keys are accessed."""

    def __init__(
        self,
        *args: object,
        _shared_keys: set[str] | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.accessed_keys: set[str] = _shared_keys if _shared_keys is not None else set()

    def __getitem__(self, key: str) -> object:
        self.accessed_keys.add(key)
        return super().__getitem__(key)

    def __contains__(self, key: object) -> bool:
        """Record string keys checked with the `in` operator."""
        if isinstance(key, str):
            self.accessed_keys.add(key)
        return super().__contains__(key)

    def __iter__(self):
        """Record all keys when iteration starts."""
        self.accessed_keys.update(super().keys())
        return super().__iter__()

    def get(self, key: str, default: object = None) -> object:
        """Track key access via .get() calls."""
        self.accessed_keys.add(key)
        return super().get(key, default)

    def pop(self, key: str, *args: object) -> object:
        """Track key access via .pop() calls."""
        self.accessed_keys.add(key)
        return super().pop(key, *args)

    def items(self):
        """Track all keys on .items() iteration."""
        self.accessed_keys.update(super().keys())
        return super().items()

    def values(self):
        """Track all keys on .values() iteration."""
        self.accessed_keys.update(super().keys())
        return super().values()


def _check_no_nan_inf(arr: np.ndarray, label: str) -> None:
    """Assert that the array contains no NaN or inf values."""
    assert not np.any(np.isnan(arr)), f"{label} contains NaN values"
    assert not np.any(np.isinf(arr)), f"{label} contains inf values"


@pytest.mark.slow
@pytest.mark.parametrize("generator_name", _generator_names())
def test_generator_full_pipeline(generator_name: str) -> None:
    """Run a generator through the full pipeline and validate its output."""
    container = Container.with_uniform_margin()
    placement = PlacementPolicy()

    result = run(
        generator=generator_name,
        seed=42,
        container=container,
        placement=placement,
    )

    obj = result.math_object

    # The generated object must contain at least one geometry type.
    has_mesh = obj.mesh is not None
    has_point_cloud = obj.point_cloud is not None
    has_curves = obj.curves is not None and len(obj.curves) > 0
    assert has_mesh or has_point_cloud or has_curves, (
        f"{generator_name} produced no geometry (no mesh, point_cloud, or curves)"
    )

    if obj.mesh is not None:
        assert obj.mesh.vertices.shape[0] > 0, f"{generator_name}: mesh has no vertices"
        assert obj.mesh.faces.shape[0] > 0, f"{generator_name}: mesh has no faces"
        _check_no_nan_inf(obj.mesh.vertices, f"{generator_name} mesh vertices")

    if obj.point_cloud is not None:
        assert obj.point_cloud.points.shape[0] > 0, (
            f"{generator_name}: point_cloud has no points"
        )
        _check_no_nan_inf(obj.point_cloud.points, f"{generator_name} point_cloud points")

    if obj.curves:
        for i, curve in enumerate(obj.curves):
            assert curve.points.shape[0] > 0, (
                f"{generator_name}: curve[{i}] has no points"
            )
            _check_no_nan_inf(curve.points, f"{generator_name} curve[{i}] points")

    obj.validate_or_raise()

    assert obj.coord_space == CoordSpace.PHYSICAL, (
        f"{generator_name}: expected PHYSICAL coord_space after transform, "
        f"got {obj.coord_space}"
    )


@pytest.mark.slow
@pytest.mark.parametrize("generator_name", _generator_names())
def test_generator_default_params_consistency(generator_name: str) -> None:
    """Verify generate() reads every key that get_default_params() declares."""
    from mathviz.core import get_generator

    gen_class = get_generator(generator_name)
    gen = gen_class()

    default_params = gen.get_default_params()
    if not default_params:
        return  # No params to check

    # Replace get_default_params with a function that returns a tracking dict.
    # Generators call `merged = self.get_default_params()` and read from `merged`.
    # Tracking the params argument would miss those reads.
    # Each call returns a fresh copy because some generators pop() keys from
    # `merged`. All copies share one accessed_keys set.
    # This test covers only generation parameters. The pipeline uses container
    # and placement but does not pass them to generate().
    shared_keys: set[str] = set()

    def _tracking_defaults() -> _AccessTrackingDict:
        return _AccessTrackingDict(default_params, _shared_keys=shared_keys)

    gen.get_default_params = _tracking_defaults  # type: ignore[assignment]
    gen.generate(seed=42)

    unused_keys = set(default_params.keys()) - shared_keys
    assert not unused_keys, (
        f"{generator_name}: get_default_params() declares keys that generate() "
        f"never reads: {unused_keys}"
    )
