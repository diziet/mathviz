"""Root test configuration — shared fixtures for parallel execution."""

import pytest

import mathviz.core.generator as _gen_mod

# Each worker saves the full registry once after discovery.
_snapshot_registry: dict | None = None
_snapshot_alias_map: dict | None = None


def _capture_snapshot() -> None:
    """Trigger discovery and snapshot the full registry state."""
    global _snapshot_registry, _snapshot_alias_map
    _gen_mod._ensure_discovered()
    _snapshot_registry = dict(_gen_mod._registry)
    _snapshot_alias_map = dict(_gen_mod._alias_map)


@pytest.fixture(autouse=True)
def _restore_registry_after_test() -> None:
    """Restore the generator registry to its state after discovery.

    Many test fixtures call ``clear_registry(suppress_discovery=True)``.
    This empties the registry and disables automatic discovery.
    When pytest-xdist assigns multiple modules to the same worker,
    tests in later modules can then see an empty registry.

    On first use, this fixture saves a copy of the registry after discovery.
    It restores that copy after each test's teardown so the next test
    starts with the complete registry.
    """
    if _snapshot_registry is None:
        _capture_snapshot()
    yield
    _gen_mod._registry.clear()
    _gen_mod._registry.update(_snapshot_registry)
    _gen_mod._alias_map.clear()
    _gen_mod._alias_map.update(_snapshot_alias_map)
    _gen_mod._discovered = True
