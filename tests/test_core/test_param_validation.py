"""Tests for validation of generator parameter keys."""

from typing import Any

import pytest

from mathviz.core.generator import GeneratorBase, clear_registry, register
from mathviz.core.math_object import MathObject

# ---------------------------------------------------------------------------
# Minimal test generator
# ---------------------------------------------------------------------------


class _DummyGenerator(GeneratorBase):
    """Minimal generator for parameter validation tests."""

    name = "dummy_validator"
    category = "test"
    resolution_params = {"grid_resolution": "Grid cells per axis"}
    _resolution_defaults = {"grid_resolution": 64}

    def get_default_params(self) -> dict[str, Any]:
        """Return the default parameters."""
        return {
            "power": 2.0,
            "max_iterations": 10,
            "extent": 1.5,
        }

    def generate(
        self,
        params: dict[str, Any] | None = None,
        seed: int = 42,
        **resolution_kwargs: Any,
    ) -> MathObject:
        """These tests never call the generate stub."""
        raise NotImplementedError


@pytest.fixture(autouse=True)
def _clean_registry() -> None:
    """Clear the registry before and after each test."""
    clear_registry(suppress_discovery=True)
    register(_DummyGenerator)
    yield
    clear_registry(suppress_discovery=True)


@pytest.fixture
def gen() -> _DummyGenerator:
    """Return a _DummyGenerator instance."""
    return _DummyGenerator()


# ---------------------------------------------------------------------------
# Unknown param raises ValueError listing valid params
# ---------------------------------------------------------------------------


def test_unknown_param_raises_valueerror(gen: _DummyGenerator) -> None:
    """Unknown param key raises ValueError naming that key."""
    with pytest.raises(ValueError, match="Unknown parameter.*'bad_key'"):
        gen.validate_param_keys({"bad_key": 42})


def test_unknown_param_lists_valid_params(gen: _DummyGenerator) -> None:
    """The error message lists all valid parameter names."""
    with pytest.raises(ValueError, match="Valid params:.*extent.*max_iterations.*power"):
        gen.validate_param_keys({"nope": 1})


def test_multiple_unknown_params_listed(gen: _DummyGenerator) -> None:
    """The error message lists all unknown parameter names."""
    with pytest.raises(ValueError, match="alpha.*beta"):
        gen.validate_param_keys({"alpha": 1, "beta": 2, "power": 3.0})


# ---------------------------------------------------------------------------
# Valid parameters pass validation
# ---------------------------------------------------------------------------


def test_valid_params_pass(gen: _DummyGenerator) -> None:
    """Recognized params do not raise."""
    gen.validate_param_keys({"power": 3.0, "max_iterations": 20})


def test_none_params_pass(gen: _DummyGenerator) -> None:
    """None params do not raise."""
    gen.validate_param_keys(None)


def test_empty_params_pass(gen: _DummyGenerator) -> None:
    """Empty dict does not raise."""
    gen.validate_param_keys({})


def test_all_default_params_pass(gen: _DummyGenerator) -> None:
    """All default param keys are accepted."""
    gen.validate_param_keys(gen.get_default_params())


# ---------------------------------------------------------------------------
# quaternion_julia accepts max_iterations (not max_iter)
# ---------------------------------------------------------------------------


def test_quaternion_julia_accepts_max_iterations() -> None:
    """quaternion_julia uses max_iterations, not max_iter."""
    clear_registry(suppress_discovery=True)
    from mathviz.generators.fractals.quaternion_julia import QuaternionJuliaGenerator

    register(QuaternionJuliaGenerator)
    qj = QuaternionJuliaGenerator()

    # max_iterations is valid
    qj.validate_param_keys({"max_iterations": 20})

    # max_iter is NOT valid
    with pytest.raises(ValueError, match="Unknown parameter.*max_iter"):
        qj.validate_param_keys({"max_iter": 20})


# ---------------------------------------------------------------------------
# Resolution param passed as regular param gets helpful error
# ---------------------------------------------------------------------------


def test_resolution_param_as_regular_param_gives_helpful_error(
    gen: _DummyGenerator,
) -> None:
    """Resolution param passed as a regular param produces a specific error."""
    with pytest.raises(ValueError, match="Resolution parameter.*grid_resolution"):
        gen.validate_param_keys({"grid_resolution": 128})


def test_resolution_param_error_mentions_correct_usage(
    gen: _DummyGenerator,
) -> None:
    """Resolution param error mentions --resolution or API field."""
    with pytest.raises(ValueError, match="--resolution.*resolution field"):
        gen.validate_param_keys({"grid_resolution": 128})


# ---------------------------------------------------------------------------
# All existing generators pass validation with their documented defaults
# ---------------------------------------------------------------------------


def _collect_generator_classes() -> list[type[GeneratorBase]]:
    """Import all generator modules and collect concrete subclasses."""
    import importlib
    import pkgutil

    import mathviz.generators as gen_pkg

    failures: list[tuple[str, Exception]] = []
    for _importer, modname, _is_pkg in pkgutil.walk_packages(
        gen_pkg.__path__, prefix="mathviz.generators."
    ):
        try:
            importlib.import_module(modname)
        except Exception as exc:
            failures.append((modname, exc))

    assert not failures, f"Failed to import generator modules: {failures}"

    # Collect all concrete subclasses with a name
    result: list[type[GeneratorBase]] = []
    queue = [GeneratorBase]
    while queue:
        parent = queue.pop()
        for child in parent.__subclasses__():
            queue.append(child)
            if child.name and not child.__abstractmethods__:
                result.append(child)
    return result


def test_all_generators_pass_validation_with_defaults() -> None:
    """Every named, concrete GeneratorBase subclass accepts its own default parameters."""
    classes = _collect_generator_classes()
    assert len(classes) > 0, "No generators discovered"

    for gen_cls in classes:
        gen_instance = gen_cls()
        defaults = gen_instance.get_default_params()
        # Validation should accept the generator's defaults.
        gen_instance.validate_param_keys(defaults)
