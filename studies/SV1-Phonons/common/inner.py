"""Common deterministic inner CV for supervised readouts. Only training rows enter."""

import hashlib
import numpy as np

SEED = 17


def partition(systems):
    """Balance three folds while holding out complete chemical systems."""
    by_key = {}
    for i, system in enumerate(systems):
        key = tuple(sorted(set(map(int, system))))
        if not key:
            raise ValueError("Empty system")
        by_key.setdefault(key, []).append(i)
    if len(by_key) < 3:
        raise ValueError("Too few systems")
    keys = sorted(by_key)
    np.random.default_rng(SEED).shuffle(keys)
    keys.sort(key=lambda k: -len(by_key[k]))
    groups = [[], [], []]
    for k in keys:
        min(groups, key=len).extend(by_key[k])
    indices = np.arange(len(systems))
    assert sorted(sum(groups, [])) == list(indices)
    for held in groups:
        held = np.array(sorted(held))
        tr = np.setdiff1d(indices, held)
        a, b = (
            {tuple(sorted(set(map(int, systems[i])))) for i in subset}
            for subset in (tr, held)
        )
        assert not a & b and not set(tr) & set(held)
        yield tr, held


def fingerprint(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i4").tobytes()).hexdigest()


def check(train, y, systems):
    value = np.asarray(y, dtype=np.float64)
    if len(train) != 1012 or len(systems) != 1012 or value.shape != (1012,):
        raise ValueError("Expected one complete outer training split")
    if not np.isfinite(value).all() or min(value) <= 0:
        raise ValueError("Invalid training target")
    return value
