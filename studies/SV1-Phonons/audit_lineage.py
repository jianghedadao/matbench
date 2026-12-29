"""Cross-check the external training roster, split assignment, and task identities."""

import hashlib
import csv
import gzip
from matbench import MatbenchBenchmark
from materialize import ROOT, read, run


def table(path):
    with gzip.open(path, "rt", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def group(system):
    number = (
        int(hashlib.sha256(("clean-17|" + system).encode()).hexdigest()[:12], 16) % 1000
    )
    return "train" if number >= 100 else "development" if number >= 50 else "held"


def main():
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    run("all")
    common = ROOT / "common"
    (task,) = MatbenchBenchmark(subset=["matbench_phonons"], autoload=False).tasks
    task.load()
    systems = {}
    for fold in task.folds:
        for key, s in task.get_test_data(fold, include_target=False).items():
            assert key not in systems
            systems[key] = "-".join(sorted({p.specie.symbol for p in s}))
    assert len(systems) == 1265 and len(set(systems.values())) == 1082
    allowed = set(systems.values())
    r = table(ROOT / "methods" / "Response" / "sources.csv.gz")
    assert len(r) == 1265 and {a["id"] for a in r} == set(systems)
    mp = {a["mp_id"] for a in r}
    assert len(mp) == 1265
    a = table(common / "external_ids.csv.gz")
    b = table(common / "external_dev.csv.gz")
    assert len(a) == 88816 and len(b) == 4875
    for label, rows in [("train", a), ("development", b)]:
        ids = {x["mp_id"] for x in rows}
        systems = {x["system"] for x in rows}
        assert len(ids) == len(rows)
        assert not ids & mp
        assert not systems & allowed
        assert all(group(s) == label for s in systems)
        print(
            label,
            len(ids),
            "IDs and",
            len(systems),
            "systems. No task ID or system overlap.",
        )
    matpes = {x["mp_id"] for x in a if x["matpes"] == "1"}
    pair = {x["mp_id"] for x in a if x["bridge"] == "1"}
    assert (len(matpes), len(pair), len(matpes & pair), len(matpes | pair)) == (
        85289,
        18832,
        15305,
        88816,
    )
    meta = read(common / "pretraining.json")
    model = common / "sv1_weights.npz"
    assert (
        hashlib.sha256(model.read_bytes()).hexdigest() == meta["numeric_state_sha256"]
    )
    parent = None
    for s in meta["stages"]:
        assert s["parent"] == parent
        parent = s["sha256"]
        print(
            s["config"],
            "checkpoint epoch",
            s["epoch"],
            "of configured",
            s["args"]["epochs"],
        )
    print("Roster, external split and four-stage provenance checks passed.")


if __name__ == "__main__":
    main()
