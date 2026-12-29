"""Fit bounded site responses and recompute the entire adapted DOS for prediction."""

import argparse
from pathlib import Path
import torch
from response import SV1
from evaluation import evaluate, geometry
from spectrum import mode_grid
import modal, site_fit


def build(x, y, out, fold, device):
    model = SV1(device)
    rows = []
    for s in x:
        ph, g, fc = model.response(geometry(s))
        features, _ = model.atoms(ph, g, fc)
        p, part = modal.peak_participation(ph, fc, *mode_grid(ph, fc))
        rows.append(
            (features, p, torch.as_tensor(part, device=device, dtype=torch.float32))
        )
    state, details = site_fit.fit(rows, y, [s.atomic_numbers for s in x])
    site_fit.archive(state, out / f"mode_{fold}.npz")
    return details


def restore(directory, fold, device):
    assert site_fit.BOUND == modal.BOUND
    model = SV1(device)
    state = site_fit.load(directory / f"mode_{fold}.npz", device)

    def predict(geom):
        ph, g, fc = model.response(geom)
        x, _ = model.atoms(ph, g, fc)
        rho = site_fit.coefficients(state, x)
        return modal.infer(ph, fc, rho)

    return predict


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--fit", action="store_true")
    a = p.parse_args()
    evaluate("SV1-Mode", a.out, a.device, a.fit, build, restore, scalar=True)
