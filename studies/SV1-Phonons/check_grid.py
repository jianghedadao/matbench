"""Compare paired q points with full enumeration. Run after materializing Mode."""

import argparse
from pathlib import Path
import sys
import numpy as np
import torch
from matbench import MatbenchBenchmark
from materialize import ROOT, read, identity


def check(root):
    root = root.resolve()
    if (
        identity(ROOT / "methods" / "Mode" / "manifest.json")
        != read(ROOT / "index.json")["methods"]["Mode"]["manifest_sha256"]
    ):
        raise ValueError("Manifest changed")
    import hashlib

    for n, digest in read(ROOT / "methods" / "Mode" / "manifest.json").items():
        assert hashlib.sha256((root / n).read_bytes()).hexdigest() == digest
    sys.path.insert(0, str(root))
    from response import SV1
    from spectrum import GRID, last_peak, points, mode_grid, matrices, thz
    from modal import correct, spectrum_after
    from evaluation import geometry

    torch.set_num_threads(1)
    rng = np.random.default_rng(17)
    model = SV1()
    (task,) = MatbenchBenchmark(subset=["matbench_phonons"], autoload=False).tasks
    task.load()
    structures = {}
    for fold in task.folds:
        x = task.get_test_data(fold, include_target=False)
        structures.update(dict(x.items()))
    assert len(structures) == 1265
    # Two diagnostic geometries and twelve regularly spaced cases.
    for i in [21, 654] + list(range(1, 673, 61)):
        key = f"mb-phonons-{i:04d}"
        ph, _, fc = model.response(geometry(structures[key]))
        n = len(ph.primitive)
        rho = rng.uniform(-0.4, 0.4, n)
        dyn, q, w = points(ph, fc)
        assert len(q) == 14896 and w[0] == 1 and w[1:].min() == w[1:].max() == 2
        coords = np.rint(q * np.array(GRID)).astype(int)
        full = np.vstack([coords, -coords[1:]])
        assert len(np.unique(full % np.array(GRID), axis=0)) == 29791
        freq, weights = mode_grid(ph, fc)
        scale = np.square(abs(freq).max() / ph.unit_conversion_factor)
        original = last_peak(freq, weights)
        corrected = last_peak(*spectrum_after(ph, fc, rho))
        q_full = np.indices(GRID, dtype=float).reshape(3, -1).T / np.array(GRID)
        q_full -= np.rint(q_full)
        base = np.empty((len(q_full), 3 * n))
        perturbed = np.empty_like(base)
        for sl, m in matrices(dyn, q_full, n):
            base[sl] = thz(np.linalg.eigvalsh(m), ph.unit_conversion_factor)
            perturbed[sl] = thz(
                np.linalg.eigvalsh(correct(m, rho, scale)), ph.unit_conversion_factor
            )
        weights = np.ones(len(q_full))
        assert original == last_peak(base, weights) and corrected == last_peak(
            perturbed, weights
        )
        print(key, "unchanged under q pairing", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode_folder", type=Path)
    check(p.parse_args().mode_folder)
