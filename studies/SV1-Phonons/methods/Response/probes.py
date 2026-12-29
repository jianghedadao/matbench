"""Construct training-only Bloch response targets from the raw Petretto DDB files."""

import csv, gzip, hashlib, re
from pathlib import Path
import numpy as np
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from scipy.optimize import linear_sum_assignment
from ddb import read_ddb
from geometry import edges

COUNT = 32


class PairingUnavailable(Exception):
    pass


def lookup():
    with gzip.open(
        Path(__file__).with_name("sources.csv.gz"), "rt", encoding="utf-8"
    ) as f:
        rows = list(csv.DictReader(f))
    assert (
        len(rows)
        == len({r["id"] for r in rows})
        == len({r["mp_id"] for r in rows})
        == 1265
    )
    return {r["id"]: (r["mp_id"], r["sha256"]) for r in rows}


def read_training_file(folder, record):
    key, expected = record
    if not re.fullmatch(r"mp-[0-9]+", key):
        raise ValueError("Invalid source id")
    raw = (Path(folder) / (key + "_DDB")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Wrong file version")
    return read_ddb(raw)


def pair(structure, ddb):
    """Match the DDB primitive basis to the geometry supplied for training."""
    z = np.asarray(structure.atomic_numbers, int)
    n = len(z)
    if n != len(ddb["z"]) or not np.array_equal(np.sort(z), np.sort(ddb["z"])):
        raise PairingUnavailable("different primitive basis")
    ref = Structure(ddb["cell"], ddb["z"], ddb["frac"])
    matcher = StructureMatcher(primitive_cell=False, scale=True)
    match = matcher.get_transformation(ref, structure)
    if match is None:
        raise PairingUnavailable("no match")
    basis, t, _ = match
    if abs(round(np.linalg.det(basis))) != 1:
        raise PairingUnavailable("non-unimodular basis")
    inv = np.rint(np.linalg.inv(basis)).astype(int)
    assert np.array_equal(inv @ basis, np.eye(3))
    src = inv @ ddb["cell"]
    lattice = structure.lattice.matrix
    u, _, vt = np.linalg.svd(src.T @ lattice)
    rotation = (u @ vt).T
    fractional = structure.frac_coords
    diff = (fractional @ inv + t)[:, None] - ddb["frac"][None]
    xyz = (diff - np.rint(diff)) @ ddb["cell"]
    mismatch = z[:, None] != ddb["z"][None]
    dist = np.linalg.norm(xyz, axis=-1)
    row, col = linear_sum_assignment(dist + 1.0e6 * mismatch)
    if mismatch[row, col].any() or dist[row, col].max() > 0.5:
        raise PairingUnavailable("ambiguous site correspondence")
    assert np.array_equal(row, np.arange(n))
    shifts = np.rint(diff[row, col]).astype(int)
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1.0e-10)
    return inv, rotation, col, shifts


def sample(structure, ddb, seed):
    """One crystal. Keep cell-image phases in the edge translations."""
    inv, rotation, col, shifts = pair(structure, ddb)
    z = np.asarray(structure.atomic_numbers)
    n = len(z)
    lattice = structure.lattice.matrix
    xyz = structure.cart_coords
    i, j, v = edges(xyz, lattice)
    image = (v - xyz[j] + xyz[i]) @ np.linalg.inv(lattice)
    np.testing.assert_allclose(image, np.rint(image), atol=1.0e-6)
    translation = np.rint(image).astype(int) @ inv + shifts[j] - shifts[i]
    rng = np.random.default_rng(seed)
    w = ddb["weights"].astype(float)
    sel = rng.choice(len(w), size=COUNT, replace=True, p=w / w.sum())
    q = ddb["q"][sel]
    h = ddb["phi"][sel].reshape(-1, n, 3, n, 3).transpose(0, 1, 3, 2, 4)
    h = (
        (rotation @ h[:, col][:, :, col] @ rotation.T)
        .transpose(0, 1, 3, 2, 4)
        .reshape(-1, 3 * n, 3 * n)
    )
    mass = ddb["mass"][col]
    invsqrt = np.repeat(mass**-0.5, 3)
    dyn = h * invsqrt[None, :, None] * invsqrt[None, None, :]
    assert np.max(abs(dyn - dyn.conj().transpose(0, 2, 1))) < 1.0e-7
    modes = rng.standard_normal((COUNT, 3 * n)) + 1j * rng.standard_normal(
        (COUNT, 3 * n)
    )
    vals, vec = np.linalg.eigh(dyn[::2])
    # Fix a global phase to reduce arithmetic differences between LAPACK backends.
    high = vec[:, :, -1].copy()
    k = np.argmax(abs(high), axis=1)
    high *= np.exp(-1j * np.angle(high[np.arange(len(high)), k]))[:, None]
    modes[::2] = high
    modes /= np.linalg.norm(modes, axis=1, keepdims=True)
    action = np.einsum("pij,pj->pi", dyn, modes)
    assert np.max(abs(action[::2] - vals[:, -1, None] * modes[::2])) < 1.0e-7
    disp = modes * invsqrt
    force = -action / invsqrt
    np.testing.assert_allclose(-np.einsum("pij,pj->pi", h, disp), force, atol=1.0e-7)
    data = np.concatenate(
        [
            x.reshape(COUNT, n, 3)
            for x in (disp.real, disp.imag, force.real, force.imag)
        ],
        axis=-1,
    )
    assert np.isfinite(data).all() and np.linalg.norm(force) > 0
    return dict(
        z=z.astype("i4"),
        mass=mass.astype("f4"),
        i=i.astype("i4"),
        j=j.astype("i4"),
        v=v.astype("f4"),
        translation=translation.astype("i4"),
        q=q.astype("f4"),
        data=data.transpose(1, 0, 2).astype("f4"),
    )


def material(structure, root, record):
    ref = read_training_file(root, record)
    return sample(structure, ref, int(record[1][:8], 16) ^ 17)


def combine(indices, rows):
    assert len(indices) == len(rows) > 0
    nodes = np.r_[0, np.cumsum([len(x["z"]) for x in rows])]
    links = np.r_[0, np.cumsum([len(x["i"]) for x in rows])]
    return dict(
        ids=np.asarray(indices),
        nodes=nodes,
        links=links,
        q=np.stack([r["q"] for r in rows]),
        **{
            k: np.concatenate([r[k] for r in rows])
            for k in ("i", "j", "z", "mass", "v", "translation", "data")
        },
    )


def from_training_structures(series, root):
    """Called with a Series obtained only from get_train_and_val_data for this fold."""
    assert len(series) == len(set(series.index)) == 1012
    index = lookup()
    ok = []
    rows = []
    skipped = {}
    for k, s in series.items():
        try:
            row = material(s, root, index[k])
        except PairingUnavailable as e:
            skipped[k] = str(e)
            continue
        rows.append(row)
        ok.append(int(k[-4:]) - 1)
    return combine(ok, rows), skipped
