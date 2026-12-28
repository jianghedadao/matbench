"""SV1-DOS. Recompute all predictions from crystal structures, then record them."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from matbench import MatbenchBenchmark
from spectrum import predict, GRID, PITCH, SIGMA
from response import SV1


def run(out, device):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    mb = MatbenchBenchmark(subset=["matbench_phonons"], autoload=False)
    (task,) = mb.tasks
    task.load()
    # Fixed external checkpoint with no downstream fit, normalization or selection.
    model = SV1(device)
    frozen = []
    seen = set()
    for fold in task.folds:
        test = task.get_test_data(fold, include_target=False)
        assert len(test) == 253 and not seen.intersection(test.index)
        seen.update(test.index)
        values = []
        for key, structure in test.items():
            geom = (
                list(map(int, structure.atomic_numbers)),
                structure.lattice.matrix.tolist(),
                structure.frac_coords.tolist(),
            )
            ph, _, fc = model.response(geom)
            values.append(predict(ph, fc))
            if len(values) % 50 == 0:
                print(
                    "Fold",
                    fold,
                    len(values),
                    "elapsed_s",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        assert len(values) == 253 and np.isfinite(values).all()
        frozen.append((int(fold), list(test.index), values))
    assert len(seen) == 1265 and len(frozen) == 5
    (out / "predictions.json").write_text(json.dumps(frozen, allow_nan=False))
    for fold, keys, values in frozen:
        task.record(
            fold,
            values,
            params=dict(
                method="SV1-DOS",
                fold=fold,
                grid=list(GRID),
                sigma_THz=SIGMA,
                pitch_THz=PITCH,
                symmetry="time reversal only",
            ),
        )
    assert task.all_folds_recorded and mb.is_valid
    mb.to_file(str(out / "results.json.gz"))
    print(
        "MAE",
        task.scores["mae"],
        "elapsed_s",
        round(time.monotonic() - start, 1),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    a = p.parse_args()
    torch.set_num_threads(1)
    run(a.out, a.device)
