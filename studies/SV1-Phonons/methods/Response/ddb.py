"""Read the atom-displacement Hessian from one raw ABINIT DDB used for fitting."""

import re
import numpy as np
from scipy.constants import physical_constants

BOHR = physical_constants["Bohr radius"][0] * 1.0e10
HA = physical_constants["Hartree energy in eV"][0]


def rms(a):
    return np.sqrt(np.mean(np.square(a)))


def field(b, key, n):
    r = re.search(rb"(?m)^\s*" + key.encode() + rb"\s+", b)
    assert r, key
    return np.fromstring(
        b[r.end() : r.end() + n * 40 + 250].replace(b"D", b"E").split(maxsplit=n)[0]
        if n == 1
        else b" ".join(
            b[r.end() : r.end() + n * 40 + 250]
            .replace(b"D", b"E")
            .split(maxsplit=n)[:n]
        ),
        sep=" ",
        count=n,
    )


def mesh_guess(q):
    mesh = np.arange(1, 121)
    residual = abs(q[:, :, None] * mesh - np.rint(q[:, :, None] * mesh)).max(0)
    assert np.all(residual.min(1) < 1e-5)
    return mesh[(residual < 1e-5).argmax(1)]


def star(q, mesh, sym):
    # A star is formed by the inverse transpose of each direct-space symmetry and time reversal.
    z = np.einsum("ni,mij->nmj", q, np.linalg.inv(sym))
    z = np.concatenate([z, -z], axis=1) * mesh
    if abs(z - np.rint(z)).max() > 1e-5:
        return None
    ids = np.ravel_multi_index(np.moveaxis(np.rint(z).astype(int) % mesh, -1, 0), mesh)
    weights = np.array([len(np.unique(row)) for row in ids])
    if len(np.unique(ids)) != mesh.prod() or weights.sum() != mesh.prod():
        return None
    return weights


def asr(raw, n):
    """Subtract the symmetric self-force drift, same shift at all q. Keep the original matrix as well."""
    m = raw.reshape(-1, n, 3, n, 3)
    b = m[0].sum(2).real
    d = 0.5 * (b + b.swapaxes(-2, -1))
    g = np.zeros((n, 3, n, 3))
    ii = np.arange(n)
    g[ii, :, ii, :] = d
    return raw - g.reshape(3 * n, 3 * n)


def symdata(sym, tn, cell, frac, Z):
    # Column fractional convention. Check both metric and species-respecting permutations.
    n = len(Z)
    g = cell @ cell.T
    dist = lambda S: abs(S.transpose(0, 2, 1) @ g @ S - g).max() / np.max(abs(g))
    opt = []
    for orient, S in enumerate((sym, sym.transpose(0, 2, 1))):
        if dist(S) > 2.0e-5:
            continue
        rel = (frac @ S.transpose(0, 2, 1) + tn[:, None, :])[:, :, None, :] - frac[
            None, None, :, :
        ]
        d = abs(rel - np.rint(rel)).max(3) + (Z[:, None] != Z[None, :])
        ip = d.argmin(2)
        if d.min(2).max() > 2.0e-5 or not np.all(
            np.sort(ip, 1) == np.arange(n)[None, :]
        ):
            continue
        shifts = np.rint(rel[np.arange(len(S))[:, None], np.arange(n)[None, :], ip])
        opt.append((orient, S, ip, shifts))
    assert opt, "no symmetry orientation"
    return opt[0]


def little_group(q, S, ip, shifts):
    qq = q @ np.linalg.inv(S)
    for j, Q in enumerate(qq):
        for tr in (False, True):
            d = Q + q if tr else Q - q
            if abs(d - np.rint(d)).max() > 1.0e-6:
                continue
            yield (j, tr, Q)


def symcomplete(h, q, S, ip, shifts):
    # Known columns span the independent perturbations in the DDB. In reduced
    # coordinates the displacement and covector transform differently. Time
    # reversal is imposed for symmetry operations taking q to -q+G.
    n = len(h) // 3
    J = np.flatnonzero(np.isfinite(h).all(0))
    M0 = np.flatnonzero(~np.isfinite(h).all(0))
    assert (
        len(J)
        and len(M0)
        and np.array_equal(M0, np.flatnonzero(~np.isfinite(h).all(1)))
    )
    group = list(little_group(q, S, ip, shifts))

    def attempt(sign):
        xs = []
        ys = []
        for j, tr, Q in group:
            phase = np.exp(sign * 2j * np.pi * (shifts[j] @ Q))
            forw = S[j]
            back = np.linalg.inv(forw).T
            X = np.zeros((n, 3, n, 3), complex)
            X[ip[j], :, np.arange(n), :] = phase[:, None, None] * forw
            X = X.reshape(3 * n, 3 * n)[:, J]
            Y = np.empty((n, 3, len(J)), complex)
            Y[ip[j]] = phase[:, None, None] * (back @ h[:, J].reshape(n, 3, len(J)))
            Y = Y.reshape(-1, len(J))
            xs.append(X.conj() if tr else X)
            ys.append(Y.conj() if tr else Y)
        x = np.hstack(xs)
        y = np.hstack(ys)
        # Determine phase convention with known rows, held out of the reconstruction.
        quality = rms(abs(h[J] @ x - y[J])) / max(1.0e-12, rms(abs(y[J])))
        return quality, x, y

    err, x, y = attempt(-1)
    direction = -1
    if err > 1.0e-4:
        e, xx, yy = attempt(1)
        if e < err:
            err, x, y = e, xx, yy
            direction = 1
    tm = x[M0]
    b = y[M0] - h[np.ix_(M0, J)] @ x[J]
    coef, _, rank, _ = np.linalg.lstsq(tm.T, b.T, rcond=1.0e-7)
    assert rank == len(M0), (rank, len(M0))
    h[np.ix_(M0, M0)] = coef.T
    return err, direction


def read_ddb(b):
    h = b.split(b"Description of the potentials")[0]
    get = lambda key, n=1: field(h, key, n)
    n = int(get("natom")[0])
    nt = int(get("ntypat")[0])
    ns = int(get("nsym")[0])
    typat = get("typat", n).astype(int) - 1
    cell = get("acell", 3)[:, None] * get("rprim", 9).reshape(3, 3) * BOHR
    frac = get("xred", 3 * n).reshape(-1, 3)
    mass = get("amu", nt)[typat]
    Z = get("znucl", nt).round().astype(int)[typat]
    sym = get("symrel", ns * 9).round().astype(int).reshape(ns, 3, 3).transpose(0, 2, 1)
    trans = get("tnons", ns * 3).reshape(ns, 3)

    rot = np.linalg.inv(cell)  # r_cart(row)=r_red(row) @ cell
    t = b.split(b"Number of data blocks=")[-1]
    nblocks = int(t.splitlines()[0].strip())
    pat = rb"(?m)^\s*2nd derivatives[^\r\n]*\:\s*(\d+)\s+qpt\s+([^\r\n]+)\r?\n"
    blocks = list(re.finditer(pat, t))[:nblocks]
    assert len(blocks) == nblocks
    q = []
    mats = []
    errors = []
    orient, sym, ip, shifts = symdata(sym, trans, cell, frac, Z)
    for j, g in enumerate(blocks):
        count = int(g.group(1))
        q.append(np.fromstring(g.group(2).replace(b"D", b"E"), count=3, sep=" "))
        end = blocks[j + 1].start() if j + 1 < len(blocks) else len(t)
        buf = t[g.end() : end].strip().replace(b"D", b"E")
        if j + 1 == len(blocks):
            buf = b"\n".join(buf.splitlines()[:count])
        arr = np.fromstring(buf, count=count * 6, sep=" ").reshape(count, 6)
        a, i, d, l = arr[:, :4].T.astype(int) - 1
        vv = arr[:, 4] + 1j * arr[:, 5]
        atomic = (i < n) & (l < n)

        ii = (3 * i + a)[atomic]
        jj = (3 * l + d)[atomic]
        h0 = np.full((3 * n, 3 * n), np.nan, complex)
        h0[ii, jj] = vv[atomic]
        h0 = np.where(np.isnan(h0), h0.conj().T, h0)
        if not np.isfinite(h0).all():
            e, _ = symcomplete(h0, q[-1], sym, ip, shifts)
            errors.append(e)
        assert np.isfinite(h0).all(), (j, count, n, np.isnan(h0).sum())
        mats.append(h0)
    q = np.array(q)
    mesh = mesh_guess(q)
    gi = int(np.argmin(np.linalg.norm(q, axis=1)))
    q[[0, gi]] = q[[gi, 0]]
    mats[0], mats[gi] = mats[gi], mats[0]
    weights = star(q, mesh, sym)
    if weights is None:
        raise ValueError("Incomplete irreducible grid")
    assert np.max(abs(q[0])) < 1.0e-8
    red = np.stack(mats)
    T0 = np.kron(np.eye(n), rot)
    raw = (T0 @ red @ T0.T) * HA
    raw = 0.5 * (raw + raw.conj().swapaxes(1, 2))
    phi = asr(raw, n)

    if not np.isfinite(phi).all():
        raise ValueError("Invalid Hessian")
    return dict(
        cell=cell,
        z=Z,
        frac=frac,
        q=np.rint(q * mesh) / mesh,
        weights=weights,
        phi=phi,
        mass=mass,
        mesh=mesh,
    )
