"""Site-resolved modification of a Hermitian dynamical matrix at fixed geometry."""

import numpy as np
from response import CM
from spectrum import mode_grid, last_peak, SIGMA, points, matrices, thz

BOUND = 0.75


def peak_participation(ph, fc, freq, multiplicity):
    """Frozen within-material proxy for the derivative of squared peak frequency.

    No peak or frequency from a reference calculation is an input. Only a local
    sensitivity model is used for fitting. Inference rediagonalizes the matrices.
    """
    p = last_peak(freq, multiplicity)
    if p <= 0 or not np.isfinite(p):
        raise ValueError("Nonpositive frozen peak")
    dyn, q, w = points(ph, fc)
    n = len(ph.primitive)
    assert np.array_equal(w, multiplicity)
    dist = (freq - p / CM) / SIGMA
    active = (abs(dist) <= 5.0) & (freq > 0)
    sel = np.flatnonzero(active.any(1))
    raw = np.exp(-0.5 * dist[sel] ** 2) * active[sel] * w[sel, None]
    raw /= raw.sum()
    scale = np.square(np.abs(freq).max() / ph.unit_conversion_factor)
    part = np.zeros(n, np.float64)
    for sl, mat in matrices(dyn, q[sel], n):
        val, vec = np.linalg.eigh(mat)
        expected = freq[sel[sl]]
        assert np.allclose(
            val, expected * abs(expected) / ph.unit_conversion_factor**2, atol=1e-8
        )
        factor = raw[sl] * (val / scale)
        part += np.einsum("qij,qj->i", abs(vec) ** 2, factor).reshape(n, 3).sum(1)
    assert part.min() >= -1e-10 and 0 < part.sum() <= 1.0000001
    return p, part


def correct(mat, rho, scale):
    """D + D R D. R repeats one bounded coefficient over three axes at each site."""
    if not np.isfinite(rho).all() or max(abs(rho)) > BOUND + 1.0e-6 or scale <= 0:
        raise ValueError("Invalid site response")
    return mat + (mat * (np.repeat(rho, 3) / scale)) @ mat


def spectrum_after(ph, fc, rho):
    """Do not add an empirical residual to the reported peak."""
    dyn, q, w = points(ph, fc)
    # The spectral radius only sets units and guarantees a bound for the correction.
    f, weights = mode_grid(ph, fc)
    assert np.array_equal(w, weights) and len(rho) == len(ph.primitive)
    scale = np.square(abs(f).max() / ph.unit_conversion_factor)
    updated = np.empty_like(f)
    for sl, mat in matrices(dyn, q, len(rho)):
        z = correct(mat, rho, scale)
        assert np.max(abs(z - z.conj().transpose(0, 2, 1))) < 1e-8
        updated[sl] = thz(np.linalg.eigvalsh(z), ph.unit_conversion_factor)
    if not np.isfinite(updated).all():
        raise ValueError("Invalid mode")
    return updated, w


def infer(ph, fc, rho):
    return last_peak(*spectrum_after(ph, fc, np.asarray(rho, dtype=float)))
