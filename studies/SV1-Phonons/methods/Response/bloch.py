"""One fresh SV1 fine-tune on permitted force responses. No scalar targets."""

import math
import numpy as np
import torch
from sv1 import load_backbone, rotate_pair, scatter

SEED = 17
EPOCHS = 32
BATCH = 32


def action(net, z, i, j, v, phase, displacements):
    """Stack real/imaginary blocks. The adjoint rotates the force back to the source cell."""
    n = len(z)
    idx = torch.cat((i, i + n))
    jdx = torch.cat((j, j + n))
    z2 = torch.cat((z, z))
    v2 = torch.cat((v, v))
    delta = rotate_pair(displacements[jdx], phase) - displacements[idx]
    dw = net.harmonic(z2, idx, jdx, v2, delta, details=True, phase=phase)[-1]
    return scatter(dw, idx, 2 * n) - scatter(
        rotate_pair(dw, phase, adjoint=True), jdx, 2 * n
    )


def tensor_records(data, device):
    nodes = data["nodes"]
    links = data["links"]
    assert len(nodes) == len(links) == len(data["ids"]) + 1
    assert (
        nodes[0] == links[0] == 0
        and (np.diff(nodes) > 0).all()
        and (np.diff(links) > 0).all()
    )
    assert nodes[-1] == len(data["z"]) == len(data["mass"]) == len(data["data"])
    assert (
        links[-1]
        == len(data["i"])
        == len(data["j"])
        == len(data["v"])
        == len(data["translation"])
    )
    assert data["data"].shape == (nodes[-1], EPOCHS, 12) and data["q"].shape == (
        len(nodes) - 1,
        EPOCHS,
        3,
    )
    assert np.all(data["mass"] > 0)

    def t(x, dtype=torch.float32):
        return torch.as_tensor(x, dtype=dtype, device=device)

    arrays = {
        k: t(data[k], torch.long if k in ("z", "i", "j") else torch.float32)
        for k in ("z", "i", "j", "v", "data", "mass")
    }
    records = []
    for h in range(len(data["ids"])):
        ns = slice(nodes[h], nodes[h + 1])
        es = slice(links[h], links[h + 1])
        assert min(data["i"][es].min(), data["j"][es].min()) >= 0
        assert max(data["i"][es].max(), data["j"][es].max()) < nodes[h + 1] - nodes[h]
        angles = (2 * np.pi) * (data["translation"][es] @ data["q"][h].astype(float).T)
        records.append(
            (
                arrays["z"][ns],
                arrays["i"][es],
                arrays["j"][es],
                arrays["v"][es],
                arrays["mass"][ns],
                arrays["data"][ns],
                t(np.cos(angles)),
                t(np.sin(angles)),
            )
        )
    return records


def batch(records, keys, epoch):
    chosen = [records[k] for k in keys]
    z, i, j, v, m, target, cos, sin = zip(*chosen)
    offset = np.cumsum([0] + [len(p) for p in z[:-1]]).tolist()
    i = torch.cat([a + b for a, b in zip(i, offset)])
    j = torch.cat([a + b for a, b in zip(j, offset)])
    sid = torch.cat([torch.full_like(a, k) for k, a in enumerate(z)])
    tr, ti, fr, fi = torch.cat([a[:, epoch] for a in target]).chunk(4, 1)
    phase = tuple(torch.cat([a[:, epoch] for a in block]) for block in (cos, sin))
    return (
        (torch.cat(z), i, j, torch.cat(v), phase, torch.cat((tr, ti))),
        torch.cat((fr, fi)),
        torch.cat(m),
        sid,
    )


def objective(pred, truth, disp, mass, sid, count):
    # Normalize each crystal separately by the squared norm of its mass-scaled reference action.
    idx = torch.cat((sid, sid))
    m = torch.cat((mass, mass))
    diff = pred - truth
    scale = scatter(truth.square().sum(1) / m, idx, count).clamp_min(1.0e-6)
    ferr = scatter(diff.square().sum(1) / m, idx, count)
    work = scatter((disp * diff).sum(1), idx, count)
    return ((ferr + work.square()) / scale).mean()


def fit(data, device):
    torch.manual_seed(SEED)
    net = load_backbone(device).requires_grad_(True).train()
    # The energy-only output branch does not participate in the harmonic force action.
    net.core.head.requires_grad_(False)
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=1.0e-4, weight_decay=0.01
    )
    rng = np.random.default_rng(SEED)
    records = tensor_records(data, device)
    history = []
    for epoch in range(EPOCHS):
        lr = 1.0e-5 + 9.0e-5 * (1 + math.cos(math.pi * epoch / (EPOCHS - 1))) * 0.5
        opt.param_groups[0]["lr"] = lr
        order = rng.permutation(len(records))
        total = 0.0
        for start in range(0, len(order), BATCH):
            keys = order[start : start + BATCH]
            inputs, truth, mass, sid = batch(records, keys, epoch)
            pred = action(net, *inputs)
            loss = objective(pred, truth, inputs[-1], mass, sid, len(keys))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(keys)
        history.append(total / len(order))
        if (epoch + 1) % 4 == 0:
            print(
                "Response epoch", epoch + 1, "train objective", history[-1], flush=True
            )
    return net.eval().requires_grad_(False), dict(
        seed=SEED, epochs=EPOCHS, batch=BATCH, loss=history
    )


def archive(net, path):
    np.savez_compressed(
        path, **{k: v.cpu().detach().numpy() for k, v in net.state_dict().items()}
    )


def load(path, device):
    net = load_backbone(device)
    with np.load(path, allow_pickle=False) as d:
        net.load_state_dict(
            {k: torch.as_tensor(d[k], device=device) for k in d.files}, strict=True
        )
    return net.eval().requires_grad_(False)
