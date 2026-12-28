"""Post-record descriptive comparison of fixed predictions. No training code imports this file."""

import json
import numpy as np
from matbench import MatbenchBenchmark
from materialize import ROOT, read, run


def measure():
    run("all")
    index = read(ROOT / "index.json")
    methods = {}
    splits = {}
    # Load and validate completed records for every method before reading any reference.
    for name in index["methods"]:
        path = ROOT / "methods" / name / "results.json.gz"
        mb = MatbenchBenchmark.from_file(str(path))
        (task,) = mb.tasks
        assert (
            mb.is_valid
            and task.all_folds_recorded
            and task.dataset_name == "matbench_phonons"
        )
        estimates = {}
        for f in task.folds:
            data = task.results[f"fold_{f}"]["data"]
            assert len(data) == 253 and not set(estimates).intersection(data)
            splits.setdefault(f, set(data))
            assert set(data) == splits[f]
            estimates.update(data)
        assert len(estimates) == 1265
        methods[name] = estimates
    # Every public target also occurs in the training partition of four folds.
    # This is a retrospective scoring script. None of its outputs feed a predictor.
    (task,) = MatbenchBenchmark(subset=["matbench_phonons"], autoload=False).tasks
    task.load()
    source = {}
    for f in task.folds:
        x, y = task.get_train_and_val_data(f)
        assert len(x) == 1012 and set(x.index).isdisjoint(splits[f])
        for k, s in x.items():
            system = "-".join(sorted({site.specie.symbol for site in s}))
            row = (system, float(y[k]))
            if k in source:
                assert source[k] == row
            source[k] = row
    keys = sorted(source)
    assert len(keys) == 1265
    lookup = {s: j for j, s in enumerate(sorted({r[0] for r in source.values()}))}
    labels = np.array([lookup[source[k][0]] for k in keys])
    counts = np.bincount(labels)
    fold = np.array(
        [next(f for f, values in splits.items() if k in values) for k in keys]
    )
    errors = {}
    metrics = {}
    for name, est in methods.items():
        e = np.array([abs(est[k] - source[k][1]) for k in keys])
        assert (
            np.isfinite(e).all()
            and abs(e.mean() - index["methods"][name]["mae"]) < 1.0e-8
        )
        errors[name] = e
        metrics[name] = dict(
            mean=float(e.mean()),
            median=float(np.median(e)),
            p90=float(np.quantile(e, 0.9)),
            folds=[float(e[fold == i].mean()) for i in range(5)],
        )
    pairs = [
        ("DOS", "Local"),
        ("Mode", "DOS"),
        ("Mode", "Local"),
        ("Mode", "Kernel"),
        ("Response", "DOS"),
        ("Response", "Mode"),
    ]
    rows = []
    for name, base in pairs:
        if name not in errors or base not in errors:
            continue
        d = errors[base] - errors[name]
        totals = np.bincount(labels, weights=d)
        rng = np.random.default_rng(17)
        sample = []
        for _ in range(100):
            ix = rng.integers(0, len(lookup), size=(100, len(lookup)))
            sample.extend((totals[ix].sum(1) / counts[ix].sum(1)).tolist())
        rows.append(
            dict(
                method=name,
                reference=base,
                mae_reduction=float(d.mean()),
                relative_reduction_pct=float(d.mean() * 100 / errors[base].mean()),
                boot95=np.percentile(sample, [2.5, 97.5]).tolist(),
                lower_error=int(sum(d > 1.0e-10)),
                same_error=int(sum(abs(d) <= 1.0e-10)),
                higher_error=int(sum(d < -1.0e-10)),
                improved_folds=sum(bool(d[fold == f].mean() > 0.0) for f in range(5)),
            )
        )
    return dict(
        n=len(keys),
        systems=len(lookup),
        seed=17,
        unit="cm^-1",
        metrics=metrics,
        contrasts=rows,
    )


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
