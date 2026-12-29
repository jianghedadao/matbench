"""Grouped kernel ridge on per-crystal descriptors with fold-local scales."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve
from inner import check, fingerprint, partition

PENALTIES = (0.001, 0.01, 0.1, 1.0)


def gram(a, b):
    d = (a.shape[1] - 9) // 2
    assert d > 0 and 2 * d + 9 == a.shape[1] == b.shape[1]
    # Gaussian kernel applied separately to mean, dispersion and nine physical scales.
    terms = []
    for block in [slice(0, d), slice(d, 2 * d), slice(2 * d, None)]:
        x = a[:, block]
        y = b[:, block]
        terms.append(np.exp(-0.5 * cdist(x, y, metric="sqeuclidean") / x.shape[1]))
    return sum(terms) / 3.0


def arrays(rows):
    x, ref = zip(*rows)
    x = np.stack(x).astype(np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(ref).all() or min(ref) <= 0:
        raise ValueError("Invalid kernel inputs")
    return x, ref


def normalize(x, model):
    return np.clip((x - model["mean"]) / model["sd"], -6.0, 6.0).astype(np.float32)


def train_one(rows, y, penalties):
    x, ref = arrays(rows)
    model = dict(mean=x.mean(0), sd=x.std(0).clip(min=1.0e-5))
    support = normalize(x, model)
    k = gram(support, support)
    v = np.log(y / ref)
    center = v.mean()
    for reg in penalties:
        m = k.copy()
        m.flat[:: len(m) + 1] += reg
        alpha = cho_solve(cho_factor(m, lower=True), v - center)
        yield dict(**model, support=support, center=center, alpha=alpha, penalty=reg)


def forecast(model, rows):
    x, ref = arrays(rows)
    return ref * np.exp(
        gram(normalize(x, model), model["support"]) @ model["alpha"] + model["center"]
    )


def fit(rows, y, systems):
    y = check(rows, y, systems)
    errors = {p: [] for p in PENALTIES}
    checks = []
    for tr, val in partition(systems):
        checks.append(
            dict(train=fingerprint(tr), held=fingerprint(val), n_held=len(val))
        )
        xt = [rows[i] for i in tr]
        xv = [rows[i] for i in val]
        for model in train_one(xt, y[tr], PENALTIES):
            pred = forecast(model, xv)
            errors[model["penalty"]].extend(abs(pred - y[val]).tolist())
    assert all(len(a) == len(rows) for a in errors.values())
    mae = {k: float(np.mean(v)) for k, v in errors.items()}
    selected = min(PENALTIES, key=mae.get)
    model = next(train_one(rows, y, [selected]))
    return model, dict(penalty=selected, inner_MAE=mae, splits=checks)


def archive(model, path):
    np.savez_compressed(path, **model)


def load(path):
    with np.load(path, allow_pickle=False) as d:
        model = {k: d[k] for k in d.files}
    assert model["support"].shape == (1012, 1041) and model["alpha"].shape == (1012,)
    return model
