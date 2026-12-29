"""Rebuild the kernel control from official structures."""

import argparse
from pathlib import Path
from response import SV1
from spectrum import mode_grid
from moments import spectral_moments, pooled
from evaluation import evaluate, geometry
import regression


def features(backbone, geom):
    ph, g, fc = backbone.response(geom)
    x, omega = backbone.atoms(ph, g, fc)
    summary = spectral_moments(*mode_grid(ph, fc))
    return pooled(x.cpu().numpy(), omega.cpu().numpy(), g["mass"], summary)


def build(x, y, out, fold, device):
    model = SV1(device)
    rows = [features(model, geometry(s)) for s in x]
    state, details = regression.fit(rows, y, [s.atomic_numbers for s in x])
    regression.archive(state, out / f"kernel_{fold}.npz")
    return details


def restore(directory, fold, device):
    model = SV1(device)
    state = regression.load(directory / f"kernel_{fold}.npz")

    def predict(geom):
        return regression.forecast(state, [features(model, geom)])[0]

    return predict


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--fit", action="store_true")
    a = p.parse_args()
    evaluate("SV1-Kernel", a.out, a.device, a.fit, build, restore, scalar=True)
