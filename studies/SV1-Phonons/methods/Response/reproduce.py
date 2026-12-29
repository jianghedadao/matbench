"""Separate auxiliary-supervision experiment. Raw DDB files are used only with --fit."""

import argparse
from pathlib import Path
from response import SV1
from evaluation import evaluate
from spectrum import predict as last_dos_peak
import bloch


def restore(directory, fold, device):
    model = SV1(device)
    model.force = bloch.load(directory / f"response_{fold}.npz", device).double()

    def predict(geom):
        ph, _, fc = model.response(geom)
        return last_dos_peak(ph, fc)

    return predict


def run(args):
    def build(x, y, out, fold, device):
        from probes import from_training_structures

        assert y is None
        samples, skipped = from_training_structures(x, args.ddb_dir)
        model, details = bloch.fit(samples, device)
        bloch.archive(model, out / f"response_{fold}.npz")
        return dict(**details, matched=len(samples["ids"]), skipped=skipped)

    evaluate(
        "SV1-Response", args.out, args.device, args.fit, build, restore, scalar=False
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--fit", action="store_true")
    p.add_argument("--ddb-dir", type=Path)
    a = p.parse_args()
    if a.fit != (a.ddb_dir is not None):
        p.error("Give --ddb-dir exactly when using --fit")
    run(a)
