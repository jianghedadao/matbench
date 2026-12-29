"""Fixed, structure-only Brillouin zone integration for all new DOS paths.

No reference spectra, empirical grid reconstruction, fractional interpolation fitted
on the benchmark, or per-material peak parameters. Frequencies are in THz here.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from phonopy.harmonic.dynamical_matrix import (
    DynamicalMatrix,
    get_dynamical_matrices_at_qpoints,
)
from response import CM

GRID = (31, 31, 31)
SIGMA = 0.1
PITCH = SIGMA / 10.0
RADIUS = 10.0


def time_reversal_grid():
    # Lexicographic reversal of this odd, centered grid maps every q onto -q.
    # Only the center is self-paired. A finite supercell need not respect all
    # primitive point-group operations, so we never identify those q points.
    grid = np.asarray(GRID, dtype=np.int64)
    assert np.all(grid % 2 == 1)
    points = np.indices(GRID).reshape(3, -1).T - grid // 2
    assert np.array_equal(points, -points[::-1])
    q = np.ascontiguousarray(points[len(points) // 2 :] / grid)
    w = np.full(len(q), 2, dtype=np.int64)
    w[0] = 1
    assert np.all(q[0] == 0) and w.sum() == np.prod(grid)
    return q, w


def points(ph, fc):
    dyn = DynamicalMatrix(
        ph.supercell,
        ph.primitive,
        np.ascontiguousarray(fc, dtype=float),
        hermitianize=True,
        lang="Rust",
    )
    if not np.isrealobj(fc):
        raise ValueError("Time-reversal sampling requires real force constants")
    q, w = time_reversal_grid()
    return dyn, q, w


def matrices(dyn, q, n):
    step = min(8192, max(8, 1600000 // (3 * n) ** 2))
    for start in range(0, len(q), step):
        part = slice(start, start + step)
        a = get_dynamical_matrices_at_qpoints(
            dyn,
            np.ascontiguousarray(q[part], dtype=float),
            is_nac=False,
            hermitianize=True,
        )
        yield part, a


def thz(lambdas, unit):
    return np.sign(lambdas) * np.sqrt(np.abs(lambdas)) * unit


def mode_grid(ph, fc):
    d, q, w = points(ph, fc)
    f = np.empty((len(q), 3 * len(ph.primitive)), float)
    for s, v in matrices(d, q, len(ph.primitive)):
        f[s] = thz(np.linalg.eigvalsh(v), ph.unit_conversion_factor)
    assert np.isfinite(f).all()
    return f, w


def last_peak(f, w):
    # Linear deposit onto the uniform frequency axis conserves integrated weight.
    # Use the entire signed grid, then take the last strictly positive local maximum.
    pad = int(round(RADIUS * SIGMA / PITCH)) + 3
    lo = min(0, int(np.floor(f.min() / PITCH))) - pad
    hi = max(0, int(np.ceil(f.max() / PITCH))) + pad
    u = (f / PITCH - lo).ravel()
    left = np.floor(u).astype(np.int64)
    weight = np.broadcast_to(np.asarray(w)[:, None], f.shape).ravel()
    frac = u - left
    mass = np.bincount(left, weight * (1.0 - frac), minlength=hi - lo + 1)
    mass += np.bincount(left + 1, weight * frac, minlength=hi - lo + 1)
    assert np.isclose(mass.sum(), weight.sum())
    density = gaussian_filter1d(mass, SIGMA / PITCH, mode="constant", truncate=RADIUS)
    peaks = find_peaks(density)[0]
    peaks = peaks[(peaks + lo > 0) & (density[peaks] > 0)]
    if len(peaks) == 0:
        return 0.0
    return float((int(peaks[-1]) + lo) * PITCH * CM)


def predict(ph, fc):
    return last_peak(*mode_grid(ph, fc))
