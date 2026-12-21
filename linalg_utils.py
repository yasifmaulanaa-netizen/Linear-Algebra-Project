"""Pure linear algebra and image transformation helpers for Linear Algebra Studio."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class MatrixAnalysis:
    """Summary properties of a square matrix."""

    determinant: float
    trace: float
    rank: int
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    is_invertible: bool


def analyze_matrix(matrix: np.ndarray, tol: float = 1e-9) -> MatrixAnalysis:
    """Compute determinant, trace, rank, and eigenpairs for a square matrix."""
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("Matrix must be square.")
    det = float(np.linalg.det(arr))
    trace = float(np.trace(arr))
    rank = int(np.linalg.matrix_rank(arr, tol=tol))
    eigvals, eigvecs = np.linalg.eig(arr)
    return MatrixAnalysis(
        determinant=det,
        trace=trace,
        rank=rank,
        eigenvalues=eigvals,
        eigenvectors=eigvecs,
        is_invertible=abs(det) > tol,
    )


def rotation_matrix_2d(angle_deg: float) -> np.ndarray:
    """Return a 2D counterclockwise rotation matrix for angle_deg."""
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s], [s, c]], dtype=float)


def shear_matrix_2d(kx: float = 0.0, ky: float = 0.0) -> np.ndarray:
    """Return a 2D shear matrix with horizontal shear kx and vertical shear ky."""
    return np.array([[1.0, kx], [ky, 1.0]], dtype=float)


def scaling_matrix_2d(sx: float = 1.0, sy: float = 1.0) -> np.ndarray:
    """Return a 2D scaling matrix."""
    return np.array([[sx, 0.0], [0.0, sy]], dtype=float)


def reflection_matrix_2d(axis: str) -> np.ndarray:
    """Return a 2D reflection matrix across 'x', 'y', or 'y=x'."""
    presets = {
        "x": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=float),
        "y": np.array([[-1.0, 0.0], [0.0, 1.0]], dtype=float),
        "y=x": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=float),
    }
    if axis not in presets:
        raise ValueError(f"Unsupported reflection axis: {axis}")
    return presets[axis]


def projection_matrix_2d(angle_deg: float) -> np.ndarray:
    """Return an orthogonal projection matrix onto the line at angle_deg."""
    rad = math.radians(angle_deg)
    u = np.array([[math.cos(rad)], [math.sin(rad)]], dtype=float)
    return u @ u.T


def rotation_matrix_3d(rx_deg: float = 0.0, ry_deg: float = 0.0, rz_deg: float = 0.0) -> np.ndarray:
    """Return a 3D rotation matrix Rz @ Ry @ Rx from Euler angles in degrees."""
    rx, ry, rz = map(math.radians, (rx_deg, ry_deg, rz_deg))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=float)
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=float)
    rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return rot_z @ rot_y @ rot_x


def interpolate_matrix(matrix: np.ndarray, t: float) -> np.ndarray:
    """Linearly interpolate between Identity and matrix at parameter t in [0, 1]."""
    arr = np.asarray(matrix, dtype=float)
    eye = np.eye(arr.shape[0], dtype=float)
    return (1.0 - t) * eye + t * arr


def transform_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply linear transformation matrix (d, d) to column-points (N, d)."""
    arr = np.asarray(matrix, dtype=float)
    pts = np.asarray(points, dtype=float)
    return pts @ arr.T


def unit_cube_edges() -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Return vertices (8, 3) and edge index pairs of the unit cube [0, 1]^3."""
    vertices = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ],
        dtype=float,
    )
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    return vertices, edges


def vector_pair_metrics(u: Iterable[float], v: Iterable[float]) -> dict[str, float | np.ndarray | None]:
    """Compute norms, dot product, angle (degrees), and 3D cross product."""
    u_vec = np.asarray(list(u), dtype=float)
    v_vec = np.asarray(list(v), dtype=float)
    norm_u = float(np.linalg.norm(u_vec))
    norm_v = float(np.linalg.norm(v_vec))
    dot = float(np.dot(u_vec, v_vec))
    angle_deg: float | None = None
    if norm_u > 1e-12 and norm_v > 1e-12:
        cos_theta = float(np.clip(dot / (norm_u * norm_v), -1.0, 1.0))
        angle_deg = float(math.degrees(math.acos(cos_theta)))
    cross = np.cross(u_vec, v_vec) if u_vec.shape == (3,) and v_vec.shape == (3,) else None
    return {
        "norm_u": norm_u,
        "norm_v": norm_v,
        "dot": dot,
        "angle_deg": angle_deg,
        "cross": cross,
    }


def create_sample_image(width: int = 360, height: int = 270) -> Image.Image:
    """Create a crisp geometric sample RGB image with Pillow for transformations and SVD."""
    x = np.linspace(0.0, 1.0, width, dtype=float)
    y = np.linspace(0.0, 1.0, height, dtype=float)
    xx, yy = np.meshgrid(x, y)

    r = np.clip(45 + 185 * xx + 35 * np.sin(6 * math.pi * yy), 0, 255)
    g = np.clip(60 + 165 * (1.0 - yy) + 30 * np.cos(5 * math.pi * xx), 0, 255)
    b = np.clip(110 + 120 * np.sin(math.pi * xx) * np.cos(math.pi * yy), 0, 255)
    base = np.stack([r, g, b], axis=-1).astype(np.uint8)

    img = Image.fromarray(base, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Geometric landmarks so rotations, shears, and SVD rank changes are visually clear
    draw.rectangle([28, 28, 128, 128], fill=(240, 88, 70), outline=(255, 255, 255), width=4)
    draw.ellipse([175, 45, 315, 185], fill=(52, 199, 169), outline=(18, 28, 45), width=4)
    draw.polygon([(60, 235), (155, 155), (245, 235)], fill=(247, 201, 72), outline=(25, 25, 35))
    draw.line([(20, height // 2), (width - 20, height // 2)], fill=(255, 255, 255), width=2)
    draw.line([(width // 2, 20), (width // 2, height - 20)], fill=(255, 255, 255), width=2)
    return img


def apply_centered_affine_image(
    image: Image.Image,
    matrix_2x2: np.ndarray,
    background: tuple[int, int, int] = (18, 22, 31),
) -> Image.Image:
    """Apply a centered 2x2 mathematical linear transformation to an RGB image.

    Converts math coordinates (y up) to image coordinates (y down) so a positive
    rotation angle rotates visually counterclockwise.
    """
    arr = np.asarray(matrix_2x2, dtype=float)
    if arr.shape != (2, 2):
        raise ValueError("Transformation matrix must be 2x2.")
    if abs(float(np.linalg.det(arr))) <= 1e-9:
        raise ValueError("Matrix is singular (det = 0) and cannot be inverted for image resampling.")

    # Convert math-space matrix to screen-space (y-down) matrix: S @ M @ S
    flip_y = np.diag([1.0, -1.0])
    screen_matrix = flip_y @ arr @ flip_y
    inv_screen = np.linalg.inv(screen_matrix)

    rgb = image.convert("RGB")
    cx, cy = rgb.width / 2.0, rgb.height / 2.0
    center = np.array([cx, cy], dtype=float)
    offset = center - inv_screen @ center

    coeffs = (
        float(inv_screen[0, 0]),
        float(inv_screen[0, 1]),
        float(offset[0]),
        float(inv_screen[1, 0]),
        float(inv_screen[1, 1]),
        float(offset[1]),
    )
    return rgb.transform(
        rgb.size,
        Image.Transform.AFFINE,
        data=coeffs,
        resample=Image.Resampling.BICUBIC,
        fillcolor=background,
    )


@dataclass(frozen=True)
class SvdImageDecomposition:
    """Precomputed channel-wise SVD factors for an image."""

    width: int
    height: int
    channels: int
    u_list: tuple[np.ndarray, ...]
    s_list: tuple[np.ndarray, ...]
    vt_list: tuple[np.ndarray, ...]
    original_array: np.ndarray

    @property
    def max_rank(self) -> int:
        return len(self.s_list[0])


def compute_image_svd(image: Image.Image, grayscale: bool = False, max_dim: int = 512) -> SvdImageDecomposition:
    """Compute per-channel compact SVD of an image, downscaling if larger than max_dim."""
    img = image.convert("L" if grayscale else "RGB")
    if max(img.size) > max_dim:
        img = img.copy()
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

    arr = np.asarray(img, dtype=float)
    if arr.ndim == 2:
        u, s, vt = np.linalg.svd(arr, full_matrices=False)
        return SvdImageDecomposition(
            width=img.width,
            height=img.height,
            channels=1,
            u_list=(u,),
            s_list=(s,),
            vt_list=(vt,),
            original_array=arr,
        )

    u_list, s_list, vt_list = [], [], []
    for ch in range(3):
        u, s, vt = np.linalg.svd(arr[:, :, ch], full_matrices=False)
        u_list.append(u)
        s_list.append(s)
        vt_list.append(vt)

    return SvdImageDecomposition(
        width=img.width,
        height=img.height,
        channels=3,
        u_list=tuple(u_list),
        s_list=tuple(s_list),
        vt_list=tuple(vt_list),
        original_array=arr,
    )


def reconstruct_svd_image(svd_data: SvdImageDecomposition, rank_k: int) -> tuple[Image.Image, dict[str, float]]:
    """Reconstruct an image using top rank_k singular values and return quality metrics."""
    k = max(1, min(int(rank_k), svd_data.max_rank))

    if svd_data.channels == 1:
        u, s, vt = svd_data.u_list[0], svd_data.s_list[0], svd_data.vt_list[0]
        recon = (u[:, :k] * s[:k]) @ vt[:k, :]
        clipped = np.clip(recon, 0, 255).astype(np.uint8)
        out_img = Image.fromarray(clipped, mode="L")
        total_energy = float(np.sum(s ** 2))
        kept_energy = float(np.sum(s[:k] ** 2))
    else:
        channels = []
        total_energy = 0.0
        kept_energy = 0.0
        for u, s, vt in zip(svd_data.u_list, svd_data.s_list, svd_data.vt_list):
            channels.append((u[:, :k] * s[:k]) @ vt[:k, :])
            total_energy += float(np.sum(s ** 2))
            kept_energy += float(np.sum(s[:k] ** 2))
        recon = np.stack(channels, axis=-1)
        clipped = np.clip(recon, 0, 255).astype(np.uint8)
        out_img = Image.fromarray(clipped, mode="RGB")

    orig = svd_data.original_array
    diff = orig - clipped.astype(float)
    orig_norm = float(np.linalg.norm(orig))
    rel_error = float(np.linalg.norm(diff) / orig_norm) if orig_norm > 0 else 0.0
    mse = float(np.mean(diff ** 2))
    psnr = float(20.0 * math.log10(255.0 / math.sqrt(mse))) if mse > 1e-12 else float("inf")

    m, n = svd_data.height, svd_data.width
    raw_params = m * n
    svd_params = k * (m + n + 1)
    storage_ratio = svd_params / raw_params if raw_params > 0 else 1.0
    energy_ratio = kept_energy / total_energy if total_energy > 0 else 1.0

    return out_img, {
        "rank_k": float(k),
        "energy_pct": energy_ratio * 100.0,
        "relative_error_pct": rel_error * 100.0,
        "psnr_db": psnr,
        "storage_pct": storage_ratio * 100.0,
    }

import numpy as np
from PIL import Image


def vector_ops_2d(a: np.ndarray, b: np.ndarray, scalar: float = 1.0):
    dot = float(np.dot(a, b))
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    angle_deg = None
    if norm_a > 0 and norm_b > 0:
        cos_theta = np.clip(dot / (norm_a * norm_b), -1.0, 1.0)
        angle_deg = float(np.degrees(np.arccos(cos_theta)))
    proj_b_on_a = (dot / (norm_a**2) * a) if norm_a > 0 else np.zeros_like(a)

    return {
        "add": a + b,
        "sub": a - b,
        "scaled_a": scalar * a,
        "dot": dot,
        "norm_a": norm_a,
        "norm_b": norm_b,
        "angle_deg": angle_deg,
        "proj_b_on_a": proj_b_on_a,
    }


def transform_matrix_2d(kind: str, angle_deg: float = 30.0, sx: float = 1.0, sy: float = 1.0, shx: float = 0.0, shy: float = 0.0):
    theta = np.radians(angle_deg)
    if kind == "Rotation":
        return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=float)
    if kind == "Scaling":
        return np.array([[sx, 0.0], [0.0, sy]], dtype=float)
    if kind == "Reflection (X-axis)":
        return np.array([[1.0, 0.0], [0.0, -1.0]], dtype=float)
    if kind == "Reflection (Y-axis)":
        return np.array([[-1.0, 0.0], [0.0, 1.0]], dtype=float)
    if kind == "Shearing":
        return np.array([[1.0, shx], [shy, 1.0]], dtype=float)
    return np.eye(2, dtype=float)


def apply_image_transform(img: Image.Image, kind: str, angle_deg: float = 30.0, sx: float = 1.0, sy: float = 1.0, shx: float = 0.0, shy: float = 0.0) -> Image.Image:
    rgb = img.convert("RGB")
    if kind == "Rotation":
        return rgb.rotate(-angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
    if kind == "Reflection (X-axis)":
        return rgb.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if kind == "Reflection (Y-axis)":
        return rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    w, h = rgb.size
    A = transform_matrix_2d(kind, angle_deg=angle_deg, sx=sx, sy=sy, shx=shx, shy=shy)
    det = np.linalg.det(A)
    if abs(det) < 1e-6:
        return rgb
    inv_A = np.linalg.inv(A)
    # Affine mapping untuk Pillow (a, b, c, d, e, f)
    return rgb.transform((w, h), Image.Transform.AFFINE, (inv_A[0, 0], inv_A[0, 1], 0.0, inv_A[1, 0], inv_A[1, 1], 0.0), resample=Image.Resampling.BICUBIC)