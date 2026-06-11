"""Shape encoding via Fourier descriptors and scalar contour statistics.

Fourier descriptors of the complex contour are translation-invariant (drop
DC term) and scale-normalized (divide by the first harmonic magnitude),
making them a compact, rotation-robust shape signature — a classical, fully
deterministic baseline that a learned encoder can later replace.
"""

from __future__ import annotations

import numpy as np

from sparc_r.perception.contour_extractor import contour_features


def fourier_descriptors(contour: np.ndarray, n_coeffs: int = 12) -> np.ndarray:
    """Magnitude of the first ``n_coeffs`` Fourier coefficients of the contour."""
    pts = np.asarray(contour, dtype=np.float64)
    if len(pts) < 4:
        return np.zeros(n_coeffs)
    z = pts[:, 0] + 1j * pts[:, 1]
    coeffs = np.fft.fft(z)
    mags = np.abs(coeffs)
    norm = mags[1] if mags[1] > 1e-9 else 1.0
    desc = mags[1 : n_coeffs + 1] / norm
    if len(desc) < n_coeffs:
        desc = np.pad(desc, (0, n_coeffs - len(desc)))
    return desc


def encode_shape(contour: list | np.ndarray, dim: int = 16) -> list[float]:
    """Shape embedding: Fourier descriptors + normalized scalar stats."""
    cnt = np.asarray(contour, dtype=np.float64)
    n_fd = max(dim - 4, 4)
    fd = fourier_descriptors(cnt, n_coeffs=n_fd)
    stats = contour_features(cnt)
    scalars = np.array(
        [
            stats["compactness"],
            stats["solidity"],
            np.log1p(stats["area"]) / 12.0,
            np.log1p(stats["perimeter"]) / 8.0,
        ]
    )
    vec = np.concatenate([fd, scalars])[:dim]
    if len(vec) < dim:
        vec = np.pad(vec, (0, dim - len(vec)))
    return vec.tolist()
