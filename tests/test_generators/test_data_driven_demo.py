"""Tests for data-driven generator demo/placeholder mode.

Verifies that soundwave, heightmap, and building_extrude generators
produce valid output when no input_file is provided, using built-in
demo data.
"""

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from mathviz.core.generator import clear_registry, register
from mathviz.generators.data_driven.building_extrude import BuildingExtrudeGenerator
from mathviz.generators.data_driven.heightmap import HeightmapGenerator
from mathviz.generators.data_driven.soundwave import SoundwaveGenerator


@pytest.fixture(autouse=True)
def _clean_registry():
    """Reset the registry and re-register the data-driven generators for each test."""
    clear_registry(suppress_discovery=True)
    register(HeightmapGenerator)
    register(BuildingExtrudeGenerator)
    register(SoundwaveGenerator)
    yield
    clear_registry(suppress_discovery=True)


def _get_geometry(obj, attr: str):
    """Return the first curve's points, the mesh vertices, or the scalar field from a MathObject."""
    if attr == "curves":
        return obj.curves[0].points
    if attr == "mesh":
        return obj.mesh.vertices
    return obj.scalar_field


# ---------------------------------------------------------------------------
# Soundwave demo tests
# ---------------------------------------------------------------------------


def test_soundwave_demo_generates_successfully() -> None:
    """When input_file is omitted, soundwave returns an object that passes validate_or_raise()."""
    gen = SoundwaveGenerator()
    obj = gen.generate(num_samples=64)
    obj.validate_or_raise()


def test_soundwave_demo_produces_valid_curve() -> None:
    """The soundwave demo produces a valid MathObject with a non-empty curve."""
    gen = SoundwaveGenerator()
    obj = gen.generate(num_samples=64)

    assert obj.curves is not None
    assert len(obj.curves) == 1
    curve = obj.curves[0]
    assert curve.points.shape == (64, 3)
    assert curve.points.dtype == np.float64
    assert not curve.closed

    # Envelope values should be non-negative
    assert np.all(curve.points[:, 1] >= 0)


# ---------------------------------------------------------------------------
# Heightmap demo tests
# ---------------------------------------------------------------------------


def test_heightmap_demo_generates_successfully() -> None:
    """When input_file is omitted, heightmap returns an object that passes validate_or_raise()."""
    gen = HeightmapGenerator()
    obj = gen.generate()
    obj.validate_or_raise()


def test_heightmap_demo_produces_valid_field() -> None:
    """The heightmap demo produces a valid MathObject with a non-empty scalar field."""
    gen = HeightmapGenerator()
    obj = gen.generate()

    assert obj.scalar_field is not None
    assert obj.scalar_field.ndim == 2
    assert obj.scalar_field.shape[0] >= 2
    assert obj.scalar_field.shape[1] >= 2
    assert obj.scalar_field.dtype == np.float64
    assert obj.bounding_box is not None


# ---------------------------------------------------------------------------
# Building extrude demo tests
# ---------------------------------------------------------------------------


def test_building_extrude_demo_generates_successfully() -> None:
    """Building_extrude without input_file returns an object that passes validate_or_raise()."""
    gen = BuildingExtrudeGenerator()
    obj = gen.generate()
    obj.validate_or_raise()


def test_building_extrude_demo_produces_valid_mesh() -> None:
    """Building_extrude demo produces a valid MathObject with non-empty geometry."""
    gen = BuildingExtrudeGenerator()
    obj = gen.generate()

    assert obj.mesh is not None
    assert len(obj.mesh.vertices) > 0
    assert len(obj.mesh.faces) > 0
    assert obj.mesh.vertices.dtype == np.float64
    assert obj.bounding_box is not None

    # The demo data has 6 buildings.
    # Each building has 8 vertices, with 4 at the bottom and 4 at the top.
    assert len(obj.mesh.vertices) >= 8


# ---------------------------------------------------------------------------
# Parametrized determinism and seed-variation tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gen_cls,attr,gen_kwargs", [
    (SoundwaveGenerator, "curves", {"num_samples": 64}),
    (HeightmapGenerator, "scalar_field", {}),
    (BuildingExtrudeGenerator, "mesh", {}),
])
def test_demo_is_deterministic(gen_cls, attr: str, gen_kwargs: dict) -> None:
    """The same seed produces identical demo geometry."""
    gen = gen_cls()
    obj1 = gen.generate(seed=123, **gen_kwargs)
    obj2 = gen.generate(seed=123, **gen_kwargs)

    np.testing.assert_array_equal(
        _get_geometry(obj1, attr), _get_geometry(obj2, attr),
    )


@pytest.mark.parametrize("gen_cls,attr,gen_kwargs", [
    (SoundwaveGenerator, "curves", {"num_samples": 64}),
    (HeightmapGenerator, "scalar_field", {}),
    (BuildingExtrudeGenerator, "mesh", {}),
])
def test_demo_different_seeds_differ(gen_cls, attr: str, gen_kwargs: dict) -> None:
    """Different seeds produce different demo geometry."""
    gen = gen_cls()
    obj1 = gen.generate(seed=1, **gen_kwargs)
    obj2 = gen.generate(seed=2, **gen_kwargs)

    assert not np.array_equal(
        _get_geometry(obj1, attr), _get_geometry(obj2, attr),
    )


# ---------------------------------------------------------------------------
# Regression tests for generators with input_file set
# ---------------------------------------------------------------------------


@pytest.fixture()
def test_wav(tmp_path: Path) -> Path:
    """Create a WAV file containing a sine wave."""
    path = tmp_path / "test.wav"
    sample_rate = 8000
    duration = 0.1
    num_samples = int(sample_rate * duration)
    t = np.linspace(0, duration, num_samples, endpoint=False)
    signal = (np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)

    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(signal.tobytes())
    return path


@pytest.fixture()
def test_png(tmp_path: Path) -> Path:
    """Create a small test PNG."""
    from PIL import Image

    img = Image.new("L", (16, 16))
    for y in range(16):
        for x in range(16):
            img.putpixel((x, y), y * 16)
    path = tmp_path / "test.png"
    img.save(path)
    return path


@pytest.fixture()
def test_geojson(tmp_path: Path) -> Path:
    """Create a GeoJSON file with a rectangle."""
    geojson = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {"height": 2.0},
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]],
                ],
            },
        }],
    }
    path = tmp_path / "buildings.geojson"
    path.write_text(json.dumps(geojson))
    return path


def test_soundwave_with_input_file_still_works(test_wav: Path) -> None:
    """With input_file, soundwave returns valid curves and records no demo_mode."""
    gen = SoundwaveGenerator()
    obj = gen.generate(params={"input_file": str(test_wav)}, num_samples=32)
    obj.validate_or_raise()
    assert obj.curves is not None
    assert "demo_mode" not in obj.parameters


def test_heightmap_with_input_file_still_works(test_png: Path) -> None:
    """With input_file, heightmap returns a valid scalar field and records no demo_mode."""
    gen = HeightmapGenerator()
    obj = gen.generate(params={"input_file": str(test_png)})
    obj.validate_or_raise()
    assert obj.scalar_field is not None
    assert "demo_mode" not in obj.parameters


def test_building_extrude_with_input_file_still_works(test_geojson: Path) -> None:
    """With input_file, building_extrude returns a valid mesh and records no demo_mode."""
    gen = BuildingExtrudeGenerator()
    obj = gen.generate(params={"input_file": str(test_geojson)})
    obj.validate_or_raise()
    assert obj.mesh is not None
    assert "demo_mode" not in obj.parameters
