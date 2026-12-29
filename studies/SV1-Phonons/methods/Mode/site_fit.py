"""Fit bounded site stiffness coefficients using scalar labels and frozen participation."""

import numpy as np
import torch
from torch import nn
from sv1 import scatter
from nodes import normalizer, normed
from inner import SEED, partition, fingerprint, check

EPOCHS = (10, 25, 50, 100)
BOUND = 0.75


class SiteHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width * 2, 96),
            nn.SiLU(),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )
        with torch.no_grad():
            self.layers[-1].weight.mul_(0.1)
            self.layers[-1].bias.zero_()

    def forward(self, x, stats, idx, n):
        x = normed(x, stats)
        count = scatter(torch.ones_like(x[:, 0]), idx, n)
        mu = scatter(x, idx, n) / count[:, None]
        return BOUND * torch.tanh(self.layers(torch.cat((x, mu[idx]), 1)).squeeze(-1))


def pack(rows, device):
    """Padding for indexing only. It does not enter any mean or objective."""
    n = max(len(t[0]) for t in rows)
    data = torch.zeros(len(rows), n, rows[0][0].shape[1], device=device)
    sensitivity = torch.zeros(len(rows), n, device=device)
    keep = torch.zeros((len(rows), n), dtype=torch.bool, device=device)
    peaks = []
    for j, (x, p, s) in enumerate(rows):
        data[j, : len(x)] = x
        sensitivity[j, : len(x)] = s
        keep[j, : len(x)] = True
        peaks.append(float(p))
    return (
        data,
        torch.tensor(peaks, dtype=torch.float32, device=device),
        sensitivity,
        keep,
    )


def proxy(model, data, ix):
    x, p, s, mask = data
    head, stats = model
    valid = mask[ix]
    idx = torch.where(valid)[0]
    r = head(x[ix][valid], stats, idx, len(ix))
    frac = scatter(s[ix][valid] * r, idx, len(ix))
    return p[ix] * torch.sqrt(1.0 + frac)


@torch.no_grad()
def coefficients(model, x):
    head, stats = model
    head.eval()
    idx = torch.zeros(len(x), dtype=torch.long, device=x.device)
    return head(x, stats, idx, 1).cpu().numpy().astype(float)


def trial(train, y, valid, epochs):
    device = train[0][0].device
    stats = normalizer(torch.cat([r[0] for r in train]), 1.0e-5)
    labels = torch.as_tensor(y, dtype=torch.float32, device=device)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    head = SiteHead(len(stats[0])).to(device)
    model = head, stats
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    data = pack(train, device)
    if valid:
        val = pack(valid, device)
    made = {}
    for epoch in range(1, max(epochs) + 1):
        head.train()
        order = torch.as_tensor(rng.permutation(len(train)), device=device)
        for start in range(0, len(train), 32):
            ix = order[start : start + 32]
            estimate = proxy(model, data, ix)
            loss = nn.functional.smooth_l1_loss(estimate, labels[ix], beta=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
        if valid and epoch in epochs:
            head.eval()
            with torch.no_grad():
                made[epoch] = (
                    proxy(model, val, torch.arange(len(valid), device=device))
                    .double()
                    .cpu()
                    .numpy()
                )
    return model, made


def fit(rows, y, systems):
    y = check(rows, y, systems)
    errors = {e: [] for e in EPOCHS}
    checks = []
    for tr, val in partition(systems):
        checks.append(
            dict(train=fingerprint(tr), held=fingerprint(val), n_held=len(val))
        )
        _, pred = trial([rows[i] for i in tr], y[tr], [rows[i] for i in val], EPOCHS)
        for ep, value in pred.items():
            errors[ep].extend(abs(value - y[val]).tolist())
    assert all(len(t) == len(rows) for t in errors.values())
    scores = {k: float(np.mean(v)) for k, v in errors.items()}
    choice = min(EPOCHS, key=scores.get)
    model, _ = trial(rows, y, [], [choice])
    return model, dict(chosen_epoch=choice, inner_proxy_MAE=scores, splits=checks)


def archive(model, path):
    head, (mu, sd) = model
    x = dict(head.state_dict(), mean=mu, sd=sd)
    np.savez_compressed(path, **{k: t.detach().cpu().numpy() for k, t in x.items()})


def load(path, device):
    with np.load(path, allow_pickle=False) as a:
        state = {k: torch.as_tensor(a[k], device=device) for k in a.files}
    stats = state.pop("mean"), state.pop("sd")
    head = SiteHead(len(stats[0])).to(device)
    head.load_state_dict(state, strict=True)
    return head.requires_grad_(False).eval(), stats
