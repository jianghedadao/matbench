"""One official task, immutable structure-only inference, score after prediction."""

import json
import time
from pathlib import Path
import numpy as np
import torch
from matbench import MatbenchBenchmark


def geometry(s):
    return (
        list(map(int, s.atomic_numbers)),
        s.lattice.matrix.tolist(),
        s.frac_coords.tolist(),
    )


def evaluate(algorithm, out, device, retrain, build, restore, scalar):
    """Build receives the train split only. The predictor receives one unlabelled structure."""
    if not __debug__:
        raise RuntimeError("Run without -O")
    torch.set_num_threads(1)
    start = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    mb = MatbenchBenchmark(subset=["matbench_phonons"], autoload=False)
    (task,) = mb.tasks
    task.load()
    sealed = []
    seen = set()
    for fold in task.folds:
        if retrain:
            x, y = task.get_train_and_val_data(fold)
            assert (
                len(x) == 1012 and x.index.equals(y.index) and len(set(x.index)) == 1012
            )
            ids = set(x.index)
            train_y = y.to_numpy(copy=True) if scalar else None
            del y
            detail = build(x, train_y, out, fold, device)
            del train_y, x
            (out / f"fit_{fold}.json").write_text(
                json.dumps(detail, indent=2, allow_nan=False)
            )
        # Re-open the numeric snapshot for each fold. All fitted statistics are fold-specific.
        predict = restore(
            out if retrain else Path(__file__).resolve().parent, fold, device
        )
        test = task.get_test_data(fold, include_target=False)
        assert len(test) == len(set(test.index)) == 253 and not seen.intersection(
            test.index
        )
        if retrain:
            assert not ids.intersection(test.index)
        seen.update(test.index)
        pred = []
        for s in test:
            pred.append(float(predict(geometry(s))))
            if len(pred) % 50 == 0:
                print(
                    algorithm,
                    fold,
                    len(pred),
                    "elapsed_s",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        assert np.isfinite(pred).all() and len(pred) == 253
        sealed.append((int(fold), list(test.index), pred))
        del predict
    assert len(seen) == 1265 and len(sealed) == 5
    (out / "predictions.json").write_text(json.dumps(sealed, allow_nan=False))
    for fold, ids, pred in sealed:
        task.record(fold, pred, params={"method": algorithm, "fold": fold, "seed": 17})
    assert mb.is_valid and task.all_folds_recorded
    mb.to_file(str(out / "results.json.gz"))
    print(
        "MAE",
        task.scores["mae"],
        "elapsed_s",
        round(time.monotonic() - start, 1),
        flush=True,
    )
