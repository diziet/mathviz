"""Extrude a circular cross-section along a curve to form a tube.

The parallel transport (Bishop) frame avoids the twisting artifacts
of Frenet-Serret frames. For closed curves, the algorithm blends
the last frame into the first to eliminate gaps at the seam.
"""

import itertools
import logging
import math
import warnings
from collections.abc import Sequence

import numpy as np

from mathviz.core.math_object import Curve, Mesh

logger = logging.getLogger(__name__)

DEFAULT_SIDES = 16
MIN_CURVE_POINTS = 2
MIN_CLOSED_CURVE_POINTS = 3
EPSILON = 1e-12

# A 3-vector of Python floats can be a tuple or a row from ndarray.tolist().
Vec3 = Sequence[float]
_AXES: tuple[Vec3, ...] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def thicken_curve(
    curve: Curve,
    radius: float,
    sides: int = DEFAULT_SIDES,
) -> Mesh:
    """Convert a curve into a tube mesh using parallel transport frames.

    A closed curve produces a seamless tube. An open curve produces
    a tube with flat caps at both ends.
    """
    if radius <= 0:
        raise ValueError(f"radius must be positive, got {radius}")
    if sides < 3:
        raise ValueError(f"sides must be >= 3, got {sides}")

    min_required = MIN_CLOSED_CURVE_POINTS if curve.closed else MIN_CURVE_POINTS
    if len(curve.points) < min_required:
        raise ValueError(
            f"Curve needs >= {min_required} points, got {len(curve.points)}"
        )

    points = curve.points
    closed = curve.closed
    _warn_self_intersection(points, radius)

    tangents = _compute_tangents(points, closed)
    normals, binormals = _compute_bishop_frames(tangents, closed)

    vertices = _build_ring_vertices(points, normals, binormals, radius, sides)
    faces = _build_tube_faces(len(points), sides, closed)

    if not closed:
        cap_verts, cap_faces = _build_caps(
            points, sides, len(vertices)
        )
        vertices = np.concatenate([vertices, cap_verts], axis=0)
        faces = np.concatenate([faces, cap_faces], axis=0)

    return Mesh(
        vertices=vertices.astype(np.float64),
        faces=faces.astype(np.int64),
    )


def _angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """Compute the angle between two unit vectors in radians."""
    return float(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0)))


def _compute_tangents(points: np.ndarray, closed: bool) -> np.ndarray:
    """Compute a unit tangent vector at each curve point."""
    tangents = np.empty_like(points)

    if closed:
        tangents = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    else:
        tangents[0] = points[1] - points[0]
        tangents[-1] = points[-1] - points[-2]
        tangents[1:-1] = points[2:] - points[:-2]

    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    norms = np.maximum(norms, EPSILON)
    return tangents / norms


def _cross(a: Vec3, b: Vec3) -> Vec3:
    """Compute the cross product of two 3-vectors in the same order of operations as np.cross."""
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a: Vec3, b: Vec3) -> float:
    """Dot product of two 3-vectors."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(v: Vec3) -> float:
    """Length of a 3-vector, as np.linalg.norm computes it: sqrt(v . v)."""
    return math.sqrt(_dot(v, v))


def _divide(v: Vec3, divisor: float) -> Vec3:
    """Divide each component of a 3-vector by divisor."""
    return (v[0] / divisor, v[1] / divisor, v[2] / divisor)


def _initial_normal(tangent: Vec3) -> Vec3:
    """Find an initial normal vector perpendicular to the tangent."""
    abs_components = [abs(c) for c in tangent]
    # min() and index() pick the first axis on a tie, as np.argmin does.
    least_parallel = _AXES[abs_components.index(min(abs_components))]
    normal = _cross(tangent, least_parallel)
    return _divide(normal, _norm(normal))


def _compute_bishop_frames(
    tangents: np.ndarray, closed: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Build parallel-transport frames along the curve.

    Each normal depends on the previous one, so the loop cannot be vectorized.
    The loop uses Python floats because calling NumPy on 3-vectors at each
    step was about 20 times slower for lorenz with 99,000 points.
    """
    tangent_rows = tangents.tolist()
    normal = _initial_normal(tangent_rows[0])
    normal_rows = [normal]
    for prev_tangent, curr_tangent in itertools.pairwise(tangent_rows):
        normal = _parallel_transport(normal, prev_tangent, curr_tangent)
        normal_rows.append(normal)

    normals = np.array(normal_rows, dtype=np.float64)
    binormals = np.cross(tangents, normals)

    if closed:
        normals, binormals = _close_frames(
            normals, binormals, tangents
        )

    return normals, binormals


def _parallel_transport(
    prev_normal: Vec3,
    prev_tangent: Vec3,
    curr_tangent: Vec3,
) -> Vec3:
    """Transport a normal from one tangent to the next via rotation."""
    axis = _cross(prev_tangent, curr_tangent)
    axis_len = _norm(axis)
    cos_angle = min(max(_dot(prev_tangent, curr_tangent), -1.0), 1.0)

    if axis_len < EPSILON:
        if cos_angle < -0.99:
            # Anti-parallel (hairpin): rotate 180° around any perpendicular axis
            perp = _initial_normal(prev_tangent)
            rotated = _rotate_around_axis(prev_normal, perp, math.pi)
        else:
            # Nearly parallel tangents require no rotation.
            return prev_normal
    else:
        rotated = _rotate_around_axis(
            prev_normal, _divide(axis, axis_len), math.acos(cos_angle)
        )

    # Make the rotated normal perpendicular to the current tangent again.
    along = _dot(rotated, curr_tangent)
    rotated = (
        rotated[0] - along * curr_tangent[0],
        rotated[1] - along * curr_tangent[1],
        rotated[2] - along * curr_tangent[2],
    )
    norm = _norm(rotated)
    if norm < EPSILON:
        # Fallback: find a fresh perpendicular to current tangent
        return _initial_normal(curr_tangent)
    return _divide(rotated, norm)


def _rotate_around_axis(vec: Vec3, axis: Vec3, angle: float) -> Vec3:
    """Rodrigues' rotation formula."""
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    cx, cy, cz = _cross(axis, vec)
    along_axis = _dot(axis, vec)
    return (
        vec[0] * cos_a + cx * sin_a + axis[0] * along_axis * (1.0 - cos_a),
        vec[1] * cos_a + cy * sin_a + axis[1] * along_axis * (1.0 - cos_a),
        vec[2] * cos_a + cz * sin_a + axis[2] * along_axis * (1.0 - cos_a),
    )


def _close_frames(
    normals: np.ndarray,
    binormals: np.ndarray,
    tangents: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend the frames of a closed curve so the last frame matches the first."""
    n = len(normals)
    # Transport last normal forward to see the mismatch angle
    transported = np.array(
        _parallel_transport(
            normals[-1].tolist(), tangents[-1].tolist(), tangents[0].tolist()
        )
    )
    correction = _angle_between(transported, normals[0])

    # Determine the sign of the correction angle.
    cross = np.cross(transported, normals[0])
    if np.dot(cross, tangents[0]) < 0:
        correction = -correction

    # Distribute the correction evenly using a vectorized form of Rodrigues' rotation formula.
    fracs = np.arange(n, dtype=np.float64) / n
    angles = fracs * correction
    cos_a = np.cos(angles)[:, np.newaxis]
    sin_a = np.sin(angles)[:, np.newaxis]
    dot_at = np.sum(tangents * normals, axis=1, keepdims=True)
    cross_tn = np.cross(tangents, normals)

    normals = normals * cos_a + cross_tn * sin_a + tangents * dot_at * (1.0 - cos_a)
    binormals = np.cross(tangents, normals)

    return normals, binormals


def _build_ring_vertices(
    points: np.ndarray,
    normals: np.ndarray,
    binormals: np.ndarray,
    radius: float,
    sides: int,
) -> np.ndarray:
    """Place a ring of vertices at each curve point."""
    angles = np.linspace(0, 2.0 * np.pi, sides, endpoint=False)
    cos_a = np.cos(angles)  # (sides,)
    sin_a = np.sin(angles)  # (sides,)

    # Broadcast: (n, 1, 3) + (n, sides, 3)
    offset_n = normals[:, np.newaxis, :] * (radius * cos_a)[np.newaxis, :, np.newaxis]
    offset_b = binormals[:, np.newaxis, :] * (radius * sin_a)[np.newaxis, :, np.newaxis]
    ring_verts = points[:, np.newaxis, :] + offset_n + offset_b

    return ring_verts.reshape(-1, 3)


def _build_tube_faces(
    num_points: int, sides: int, closed: bool
) -> np.ndarray:
    """Connect adjacent rings with triangle pairs (vectorized)."""
    num_segments = num_points if closed else num_points - 1
    i = np.arange(num_segments)[:, np.newaxis]
    j = np.arange(sides)[np.newaxis, :]
    i_next = (i + 1) % num_points
    j_next = (j + 1) % sides

    a = i * sides + j
    b = i * sides + j_next
    c = i_next * sides + j_next
    d = i_next * sides + j

    tri1 = np.stack([a, d, c], axis=-1)
    tri2 = np.stack([a, c, b], axis=-1)
    faces = np.concatenate([tri1, tri2], axis=1)
    return faces.reshape(-1, 3).astype(np.int64)


def _build_caps(
    points: np.ndarray,
    sides: int,
    vertex_offset: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build flat disk caps at both ends of an open curve."""
    cap_verts = []
    cap_faces = []

    for end_idx, flip in [(0, True), (-1, False)]:
        center = points[end_idx]
        center_vidx = vertex_offset + len(cap_verts)
        cap_verts.append(center)

        # Reuse the ring vertices by referencing their indices in the tube mesh.
        if end_idx == 0:
            ring_base = 0
        else:
            ring_base = (len(points) - 1) * sides

        for j in range(sides):
            j_next = (j + 1) % sides
            a = ring_base + j
            b = ring_base + j_next
            if flip:
                cap_faces.append([center_vidx, b, a])
            else:
                cap_faces.append([center_vidx, a, b])

    cap_verts_arr = np.array(cap_verts, dtype=np.float64)
    cap_faces_arr = np.array(cap_faces, dtype=np.int64)
    return cap_verts_arr, cap_faces_arr


def _warn_self_intersection(points: np.ndarray, radius: float) -> None:
    """Warn if the tube radius is large relative to the shortest segment length."""
    if len(points) < 3:
        return

    segments = np.diff(points, axis=0)
    seg_lengths = np.linalg.norm(segments, axis=1)
    min_seg = np.min(seg_lengths[seg_lengths > 0]) if np.any(seg_lengths > 0) else 0.0

    if min_seg > 0 and radius > min_seg:
        warnings.warn(
            f"Tube radius {radius:.4f} exceeds minimum segment length "
            f"{min_seg:.4f}; self-intersection likely",
            stacklevel=2,
        )
