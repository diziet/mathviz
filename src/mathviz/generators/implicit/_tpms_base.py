"""Shared base class for triply periodic minimal surface (TPMS) generators.

All TPMS generators use the same parameters (periods, voxel_resolution).
They compute bounds, validate parameters, and run generate() the same way.
Each subclass supplies only the function that evaluates its scalar field.
"""

import logging
from abc import abstractmethod
from typing import Any

import numpy as np

from mathviz.core.generator import GeneratorBase
from mathviz.core.math_object import MathObject
from mathviz.core.representation import RepresentationConfig, RepresentationType
from mathviz.shared.marching_cubes import SpatialBounds, bounds_to_bbox, extract_mesh

logger = logging.getLogger(__name__)

DEFAULT_PERIODS = 2
DEFAULT_VOXEL_RESOLUTION = 128
MIN_VOXEL_RESOLUTION = 4
MIN_PERIODS = 1


def compute_tpms_bounds(periods: int) -> SpatialBounds:
    """Compute cubic spatial bounds for the given number of TPMS periods."""
    extent = periods * 2 * np.pi
    half = extent / 2.0
    return SpatialBounds(
        min_corner=(-half, -half, -half),
        max_corner=(half, half, half),
    )


def validate_tpms_params(periods: int, voxel_resolution: int) -> None:
    """Raise ValueError if any TPMS parameter is invalid."""
    if periods < MIN_PERIODS:
        raise ValueError(
            f"periods must be >= {MIN_PERIODS}, got {periods}"
        )
    if voxel_resolution < MIN_VOXEL_RESOLUTION:
        raise ValueError(
            f"voxel_resolution must be >= {MIN_VOXEL_RESOLUTION}, "
            f"got {voxel_resolution}"
        )


class TPMSGeneratorBase(GeneratorBase):
    """Base class for TPMS generators that share periods and voxel_resolution.

    Each subclass must implement ``evaluate_field`` to evaluate the scalar field
    for its TPMS equation. The base class processes and validates parameters,
    computes bounds, runs marching cubes, and provides metadata.
    """

    category = "implicit"
    resolution_params = {
        "voxel_resolution": "Number of voxels per axis (N³ cost)",
    }
    _resolution_defaults = {"voxel_resolution": DEFAULT_VOXEL_RESOLUTION}

    @abstractmethod
    def evaluate_field(
        self, voxel_resolution: int, bounds: SpatialBounds,
    ) -> np.ndarray:
        """Evaluate the TPMS scalar field on an N³ voxel grid."""
        ...

    def get_default_params(self) -> dict[str, Any]:
        """Return default parameters for this TPMS generator."""
        return {
            "periods": DEFAULT_PERIODS,
        }

    def generate(
        self,
        params: dict[str, Any] | None = None,
        seed: int = 42,
        **resolution_kwargs: Any,
    ) -> MathObject:
        """Apply marching cubes to the implicit field to generate a TPMS mesh."""
        merged = self.get_default_params()
        if params:
            merged.update(params)

        if "cell_size" in merged:
            logger.warning(
                "cell_size parameter is deprecated and ignored; "
                "use periods to control spatial extent"
            )
            merged.pop("cell_size")

        periods = int(merged["periods"])
        voxel_resolution = int(
            resolution_kwargs.get("voxel_resolution", DEFAULT_VOXEL_RESOLUTION)
        )

        validate_tpms_params(periods, voxel_resolution)
        merged["voxel_resolution"] = voxel_resolution

        bounds = compute_tpms_bounds(periods)
        field = self.evaluate_field(voxel_resolution, bounds)
        mesh = extract_mesh(field, bounds, isolevel=0.0)
        bbox = bounds_to_bbox(bounds)

        logger.info(
            "Generated %s: periods=%d, voxel_resolution=%d, "
            "vertices=%d, faces=%d",
            self.name, periods, voxel_resolution,
            len(mesh.vertices), len(mesh.faces),
        )

        return MathObject(
            mesh=mesh,
            generator_name=self.resolved_name or self.name,
            category=self.category,
            parameters=merged,
            seed=seed,
            bounding_box=bbox,
        )

    def get_default_representation(self) -> RepresentationConfig:
        """Return the recommended representation for TPMS surfaces."""
        return RepresentationConfig(type=RepresentationType.SURFACE_SHELL)
