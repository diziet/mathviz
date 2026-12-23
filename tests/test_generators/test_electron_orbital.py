"""Tests for hydrogen atom electron orbital generator.

The 1s mesh has a radial std/mean under 0.05. The 2p0 mesh is longer in z
than in x, with more than 10 vertices above z=0.5 and more than 10 below
z=-0.5. The 3d0 mesh has more than 100 vertices and more than 100 faces.
Invalid n, l or m raises ValueError. The generator is registered as
electron_orbital and hydrogen_orbital, and its default representation is
SURFACE_SHELL.
"""

import numpy as np
import pytest

from mathviz.core.generator import clear_registry, get_generator, register
from mathviz.core.representation import RepresentationType
from mathviz.generators.physics.electron_orbital import ElectronOrbitalGenerator

# Low resolution for fast tests
_TEST_VOXEL_RES = 32


@pytest.fixture(autouse=True)
def _clean_registry():
    """Reset the registry and register only ElectronOrbitalGenerator."""
    clear_registry(suppress_discovery=True)
    register(ElectronOrbitalGenerator)
    yield
    clear_registry(suppress_discovery=True)


@pytest.fixture
def gen() -> ElectronOrbitalGenerator:
    """Return an ElectronOrbitalGenerator instance."""
    return ElectronOrbitalGenerator()


class TestSphereOrbital:
    """The (1,0,0) s-orbital produces a roughly spherical isosurface."""

    def test_s_orbital_is_roughly_spherical(
        self, gen: ElectronOrbitalGenerator
    ) -> None:
        """The 1s orbital has a roughly spherical isosurface."""
        obj = gen.generate(
            params={"n": 1, "l": 0, "m": 0},
            voxel_resolution=_TEST_VOXEL_RES,
        )
        obj.validate_or_raise()
        assert obj.mesh is not None
        assert len(obj.mesh.vertices) > 0

        # Check sphericity: std/mean of radial distances should be small
        dists = np.linalg.norm(obj.mesh.vertices, axis=1)
        relative_spread = dists.std() / dists.mean()
        assert relative_spread < 0.05, (
            f"1s orbital not spherical enough: std/mean={relative_spread:.3f}"
        )

    def test_s_orbital_centered_at_origin(
        self, gen: ElectronOrbitalGenerator
    ) -> None:
        """The centroid of the 1s orbital is near the origin."""
        obj = gen.generate(
            params={"n": 1, "l": 0, "m": 0},
            voxel_resolution=_TEST_VOXEL_RES,
        )
        centroid = obj.mesh.vertices.mean(axis=0)
        assert np.allclose(centroid, 0, atol=0.5), (
            f"1s orbital centroid {centroid} not near origin"
        )


class TestDumbbellOrbital:
    """The (2,1,0) p-orbital has two lobes that form a dumbbell shape."""

    def test_p_orbital_has_two_lobes(
        self, gen: ElectronOrbitalGenerator
    ) -> None:
        """The 2p0 mesh has vertices both above and below z=0."""
        obj = gen.generate(
            params={"n": 2, "l": 1, "m": 0},
            voxel_resolution=_TEST_VOXEL_RES,
        )
        obj.validate_or_raise()
        assert obj.mesh is not None

        verts = obj.mesh.vertices
        above = verts[verts[:, 2] > 0.5]
        below = verts[verts[:, 2] < -0.5]
        assert len(above) > 10, "Expected vertices in upper lobe"
        assert len(below) > 10, "Expected vertices in lower lobe"

    def test_p_orbital_is_not_spherical(
        self, gen: ElectronOrbitalGenerator
    ) -> None:
        """The 2p0 mesh extends farther along the z-axis than along the x-axis."""
        obj = gen.generate(
            params={"n": 2, "l": 1, "m": 0},
            voxel_resolution=_TEST_VOXEL_RES,
        )
        verts = obj.mesh.vertices
        z_range = verts[:, 2].max() - verts[:, 2].min()
        x_range = verts[:, 0].max() - verts[:, 0].min()
        assert z_range > x_range, (
            f"p orbital should be elongated along z: z_range={z_range}, "
            f"x_range={x_range}"
        )


class TestInvalidQuantumNumbers:
    """Invalid quantum numbers raise ValueError."""

    def test_l_ge_n_raises(self, gen: ElectronOrbitalGenerator) -> None:
        """generate raises ValueError when l >= n."""
        with pytest.raises(ValueError, match="l must be < n"):
            gen.generate(
                params={"n": 1, "l": 1, "m": 0},
                voxel_resolution=_TEST_VOXEL_RES,
            )

    def test_l_equals_n_raises(self, gen: ElectronOrbitalGenerator) -> None:
        """l == n is invalid."""
        with pytest.raises(ValueError, match="l must be < n"):
            gen.generate(
                params={"n": 2, "l": 2, "m": 0},
                voxel_resolution=_TEST_VOXEL_RES,
            )

    def test_abs_m_gt_l_raises(self, gen: ElectronOrbitalGenerator) -> None:
        """|m| > l is invalid."""
        with pytest.raises(ValueError, match=r"\|m\| must be <= l"):
            gen.generate(
                params={"n": 3, "l": 1, "m": 2},
                voxel_resolution=_TEST_VOXEL_RES,
            )

    def test_negative_n_raises(self, gen: ElectronOrbitalGenerator) -> None:
        """n < 1 is invalid."""
        with pytest.raises(ValueError, match="n must be >= 1"):
            gen.generate(
                params={"n": 0, "l": 0, "m": 0},
                voxel_resolution=_TEST_VOXEL_RES,
            )


class TestRegistration:
    """Tests for generator registration and lookup."""

    def test_registered_by_name(self) -> None:
        """Can look up generator by canonical name."""
        cls = get_generator("electron_orbital")
        assert cls is ElectronOrbitalGenerator

    def test_registered_by_alias(self) -> None:
        """Can look up generator by alias."""
        cls = get_generator("hydrogen_orbital")
        assert cls is ElectronOrbitalGenerator


class TestRepresentation:
    """The default representation is SURFACE_SHELL."""

    def test_default_representation(
        self, gen: ElectronOrbitalGenerator
    ) -> None:
        """The default representation is SURFACE_SHELL."""
        rep = gen.get_default_representation()
        assert rep.type == RepresentationType.SURFACE_SHELL


class TestMetadata:
    """For n=2, l=1, m=0, the MathObject records all three parameters and a bounding box.
    Its generator_name is "electron_orbital" and its category is "physics"."""

    def test_metadata_fields(self, gen: ElectronOrbitalGenerator) -> None:
        """MathObject records the generator's name, category, and parameters."""
        obj = gen.generate(
            params={"n": 2, "l": 1, "m": 0},
            voxel_resolution=_TEST_VOXEL_RES,
        )
        assert obj.generator_name == "electron_orbital"
        assert obj.category == "physics"
        assert obj.parameters["n"] == 2
        assert obj.parameters["l"] == 1
        assert obj.parameters["m"] == 0
        assert obj.bounding_box is not None


class TestDeterminism:
    """The same parameters produce identical output."""

    def test_same_params_same_mesh(
        self, gen: ElectronOrbitalGenerator
    ) -> None:
        """Two runs with identical parameters produce the same mesh."""
        kwargs = dict(
            params={"n": 2, "l": 1, "m": 0},
            voxel_resolution=_TEST_VOXEL_RES,
        )
        obj1 = gen.generate(**kwargs)
        obj2 = gen.generate(**kwargs)
        np.testing.assert_array_equal(obj1.mesh.vertices, obj2.mesh.vertices)
        np.testing.assert_array_equal(obj1.mesh.faces, obj2.mesh.faces)


class TestDzSquaredOrbital:
    """The (3,2,0) d_z² orbital produces a valid mesh."""

    def test_d_orbital_has_mesh(self, gen: ElectronOrbitalGenerator) -> None:
        """The 3d0 (dz²) orbital generates a valid mesh."""
        obj = gen.generate(
            params={"n": 3, "l": 2, "m": 0},
            voxel_resolution=_TEST_VOXEL_RES,
        )
        obj.validate_or_raise()
        assert obj.mesh is not None
        assert len(obj.mesh.vertices) > 100
        assert len(obj.mesh.faces) > 100


class TestValidParamCombinations:
    """get_valid_param_combinations returns only valid combinations of quantum numbers."""

    def test_all_combos_are_valid(
        self, gen: ElectronOrbitalGenerator
    ) -> None:
        """Every returned (n,l,m) tuple satisfies quantum number rules."""
        combos = gen.get_valid_param_combinations(max_n=4)
        for n, l, m in combos:  # noqa: E741 - quantum number l
            assert 1 <= n <= 4
            assert 0 <= l < n
            assert abs(m) <= l

    def test_combo_count(self, gen: ElectronOrbitalGenerator) -> None:
        """n=1..4 yields exactly 30 valid combinations."""
        combos = gen.get_valid_param_combinations(max_n=4)
        # n=1: 1, n=2: 4, n=3: 9, n=4: 16 → total 30
        assert len(combos) == 30
