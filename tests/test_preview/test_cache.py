"""Tests for the disk-based generation cache, its UI indicator, and cache invalidation."""

import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mathviz.core.generator import register
from mathviz.generators.parametric.torus import TorusGenerator
from mathviz.preview.disk_cache import DiskCache
from mathviz.preview.server import app, get_cache, reset_cache


def _ensure_torus_registered() -> None:
    """Re-register the torus generator if missing from the registry."""
    import mathviz.core.generator as gen_mod

    if "torus" not in gen_mod._alias_map:
        gen_mod._discovered = True
        register(TorusGenerator)


# --- Fixtures ---


@pytest.fixture(autouse=True)
def _ensure_generators() -> None:
    """Register torus if it is missing. Reset the cache before the test."""
    _ensure_torus_registered()
    reset_cache()


@pytest.fixture
def client() -> TestClient:
    """Return a FastAPI test client."""
    return TestClient(app)


@pytest.fixture
def tmp_cache_dir(tmp_path: Path) -> Path:
    """Return a temporary cache directory."""
    cache_dir = tmp_path / "test_cache"
    cache_dir.mkdir()
    return cache_dir


@pytest.fixture
def disk_cache(tmp_cache_dir: Path) -> DiskCache:
    """Return a DiskCache that uses a temporary directory."""
    return DiskCache(cache_dir=tmp_cache_dir)


def _torus_payload(**overrides: Any) -> dict[str, Any]:
    """Build a standard torus generation request."""
    payload: dict[str, Any] = {
        "generator": "torus",
        "params": {"major_radius": 1.0, "minor_radius": 0.4},
        "seed": 42,
        "resolution": {"grid_resolution": 16},
    }
    payload.update(overrides)
    return payload


def _put_entry(
    dc: DiskCache,
    key: str,
    *,
    generator_name: str = "torus",
    seed: int = 42,
    params: dict[str, Any] | None = None,
    mesh_data: bytes | None = None,
    cloud_data: bytes | None = None,
) -> None:
    """Store a cache entry. Defaults: torus, seed 42, no params, no mesh or cloud data."""
    dc.put(
        key,
        generator_name=generator_name,
        params=params or {},
        seed=seed,
        resolution_kwargs={},
        container_kwargs={},
        mesh_data=mesh_data,
        cloud_data=cloud_data,
    )


# --- Same request twice: second call serves from cache ---


class TestCacheHit:
    """Same request twice should serve from cache on second call."""

    def test_second_call_is_cache_hit(self, client: TestClient) -> None:
        """The response to the second identical request includes X-Cache: HIT."""
        payload = _torus_payload()
        resp1 = client.post("/api/generate", json=payload)
        assert resp1.status_code == 200
        assert resp1.headers["x-cache"] == "MISS"

        resp2 = client.post("/api/generate", json=payload)
        assert resp2.status_code == 200
        assert resp2.headers["x-cache"] == "HIT"
        assert resp1.json()["geometry_id"] == resp2.json()["geometry_id"]


# --- Different parameters produce a cache miss ---


class TestCacheMiss:
    """Different parameters produce a cache miss."""

    def test_different_params_produce_miss(self, client: TestClient) -> None:
        """When the parameters change, the response includes X-Cache: MISS."""
        resp1 = client.post("/api/generate", json=_torus_payload())
        assert resp1.status_code == 200
        assert resp1.headers["x-cache"] == "MISS"

        resp2 = client.post(
            "/api/generate",
            json=_torus_payload(params={"major_radius": 2.0, "minor_radius": 0.3}),
        )
        assert resp2.status_code == 200
        assert resp2.headers["x-cache"] == "MISS"
        assert resp1.json()["geometry_id"] != resp2.json()["geometry_id"]


# --- force: true bypasses the cache ---


class TestForceRegenerate:
    """force: true bypasses the cache."""

    def test_force_bypasses_cache(self, client: TestClient) -> None:
        """A request with force=true returns MISS even on the second call."""
        payload = _torus_payload()
        resp1 = client.post("/api/generate", json=payload)
        assert resp1.status_code == 200
        assert resp1.headers["x-cache"] == "MISS"

        force_payload = _torus_payload(force=True)
        resp2 = client.post("/api/generate", json=force_payload)
        assert resp2.status_code == 200
        assert resp2.headers["x-cache"] == "MISS"


# --- POST /api/cache/clear ---


class TestCacheClear:
    """POST /api/cache/clear removes all cached files."""

    def test_clear_removes_entries(self, client: TestClient) -> None:
        """Clearing the cache removes all entries."""
        client.post("/api/generate", json=_torus_payload())
        assert get_cache().size == 1

        resp = client.post("/api/cache/clear")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert get_cache().size == 0


# --- X-Cache header present ---


class TestXCacheHeader:
    """X-Cache header should be present in all generate responses."""

    def test_xcache_header_on_miss(self, client: TestClient) -> None:
        """The response to the first request includes X-Cache: MISS."""
        resp = client.post("/api/generate", json=_torus_payload())
        assert "x-cache" in resp.headers
        assert resp.headers["x-cache"] == "MISS"

    def test_xcache_header_on_hit(self, client: TestClient) -> None:
        """The response to the second identical request includes X-Cache: HIT."""
        payload = _torus_payload()
        client.post("/api/generate", json=payload)
        resp = client.post("/api/generate", json=payload)
        assert "x-cache" in resp.headers
        assert resp.headers["x-cache"] == "HIT"


# --- Cache directory created automatically ---


class TestDiskCacheAutoCreate:
    """DiskCache creates the cache directory on first use."""

    def test_cache_dir_created_on_put(self, tmp_path: Path) -> None:
        """DiskCache creates the cache directory when it stores the first entry."""
        cache_dir = tmp_path / "new_cache"
        assert not cache_dir.exists()
        dc = DiskCache(cache_dir=cache_dir)
        _put_entry(dc, "testkey", mesh_data=b"fake-mesh-data")
        assert cache_dir.is_dir()
        assert (cache_dir / "testkey" / "metadata.json").is_file()


# --- Cache size limit and eviction ---


class TestCacheSizeLimit:
    """The cache evicts the oldest entries to stay within its size limit."""

    def test_evicts_oldest_when_full(self, tmp_cache_dir: Path) -> None:
        """Oldest entry is evicted when cache exceeds size limit."""
        dc = DiskCache(cache_dir=tmp_cache_dir, max_size_bytes=500)

        _put_entry(dc, "key1", generator_name="gen1", seed=1, mesh_data=b"x" * 100)
        assert dc.get("key1") is not None

        time.sleep(0.05)
        _put_entry(dc, "key2", generator_name="gen2", seed=2, mesh_data=b"y" * 100)

        time.sleep(0.05)
        _put_entry(dc, "key3", generator_name="gen3", seed=3, mesh_data=b"z" * 300)

        assert dc.get("key1") is None
        assert dc.get("key3") is not None


# --- Preview HTML contains force-regenerate button ---


class TestRegenerateButton:
    """The preview HTML contains a button to force regeneration."""

    def test_regenerate_button_in_html(self, client: TestClient) -> None:
        """The viewer HTML contains a regenerate button."""
        resp = client.get("/")
        assert resp.status_code == 200
        assert 'id="regenerate-btn"' in resp.text


# --- UI shows Cached badge ---


class TestCachedBadge:
    """The preview HTML contains the Cached badge element."""

    def test_cache_badge_in_html(self, client: TestClient) -> None:
        """The viewer HTML contains a cache badge element."""
        resp = client.get("/")
        assert resp.status_code == 200
        assert 'id="cache-badge"' in resp.text
        assert "Cached" in resp.text


# --- DiskCache unit tests ---


class TestDiskCacheUnit:
    """Unit tests for DiskCache operations."""

    def test_get_nonexistent_returns_none(self, disk_cache: DiskCache) -> None:
        """DiskCache.get returns None if the key does not exist."""
        assert disk_cache.get("nonexistent") is None

    def test_put_and_get(self, disk_cache: DiskCache) -> None:
        """DiskCache.get returns the stored entry."""
        _put_entry(
            disk_cache, "abc123",
            params={"r": 1.0}, mesh_data=b"mesh-data", cloud_data=b"cloud-data",
        )
        entry = disk_cache.get("abc123")
        assert entry is not None
        assert entry.generator_name == "torus"
        assert entry.seed == 42
        assert entry.has_mesh is True
        assert entry.has_cloud is True

    def test_mesh_and_cloud_paths(self, disk_cache: DiskCache) -> None:
        """The mesh and cloud file paths point to the stored mesh and cloud data, respectively."""
        _put_entry(
            disk_cache, "pathtest",
            seed=1, mesh_data=b"glb-content", cloud_data=b"ply-content",
        )
        mesh_path = disk_cache.get_mesh_path("pathtest")
        cloud_path = disk_cache.get_cloud_path("pathtest")
        assert mesh_path is not None
        assert mesh_path.read_bytes() == b"glb-content"
        assert cloud_path is not None
        assert cloud_path.read_bytes() == b"ply-content"

    def test_clear_removes_all(self, disk_cache: DiskCache) -> None:
        """DiskCache.clear removes all cached entries."""
        for i in range(3):
            _put_entry(disk_cache, f"key{i}", generator_name=f"gen{i}", seed=i)
        count = disk_cache.clear()
        assert count == 3
        assert disk_cache.get("key0") is None

    def test_total_size_bytes(self, disk_cache: DiskCache) -> None:
        """Total size reflects stored data."""
        assert disk_cache.total_size_bytes() == 0
        _put_entry(disk_cache, "sizetest", generator_name="t", seed=1, mesh_data=b"x" * 1000)
        assert disk_cache.total_size_bytes() > 1000
