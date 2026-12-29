"""Fixed material descriptors. No peak detection, extreme mode or quantile features."""

import numpy as np


def spectral_moments(freq, weights):
    # Root power means of absolute signed frequencies in THz, over all modes and q.
    f = np.abs(freq)
    weight = weights[:, None] / (weights.sum() * freq.shape[1])
    return np.array([np.sum(weight * f**k) ** (1.0 / k) for k in (1, 2, 3, 4)])


def pooled(x, onsite, mass, moments):
    x, onsite, mass, moments = [
        np.asarray(a, dtype=float) for a in (x, onsite, mass, moments)
    ]
    assert x.ndim == 2 and onsite.shape == mass.shape == (len(x),)
    assert moments.shape == (4,) and min(onsite) > 0 and min(mass) > 0
    # The anchor is a root-mean-square of local 3x3 block scales. It is not a band edge.
    ref = np.sqrt(np.mean(onsite**2))
    base = np.column_stack([np.log(mass), np.log(onsite)])
    scales = np.r_[base.mean(0), base.std(0), np.log(moments), np.log(ref)]
    z = np.r_[x.mean(0), x.std(0), scales]
    assert np.isfinite(z).all()
    return z, ref
