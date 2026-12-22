"""Learn word-local coefficients via robust regression against ONLY a language model's own answers.
No imports of testing code, no reference arithmetic on the operands."""

import numpy as np
from pathlib import Path
from problems import OPS, load, save
from time import perf_counter as clock
import struct


def inputs(path="traces", count=None):
    rows = {}
    for f in sorted(Path(path).glob("*.json")):
        doc = load(f)
        assert doc["model"] == "dm"
        for r in doc["examples"]:
            a, o, b = r["x"]
            if 1 <= len(r["y"]) <= max(len(a), len(b)) + 1:
                rows[tuple(r["x"])] = r["y"]
    return rows


def features(rows, mode):
    """The same model family for all operators. Place value is an explicit architectural prior."""
    xs = list(rows)
    n = len(xs)
    x = np.zeros((n, 100), np.float64)
    y = np.zeros(n)
    weight = np.zeros(n)
    for i, (l, o, r) in enumerate(xs):
        m = max(len(l), len(r))
        l = l.zfill(m)
        r = r * m if mode == 1 and len(r) == 1 else r.zfill(m)
        for j, (a, b) in enumerate(zip(l[::-1], r[::-1])):
            x[i, int(a + b)] += 10**j
        y[i] = int(rows[xs[i]])
        weight[i] = 10.0 ** (1 - m)
    return x, y, weight


def robust(x, y, w, smooth=0):
    # Iteratively reweighted least squares. An integer local potential is shared by all columns.
    A = x * w[:, None]
    b = y * w
    if smooth:
        grid = np.eye(100).reshape(10, 10, 100)
        D = np.vstack([np.diff(grid, n=2, axis=i).reshape(-1, 100) for i in [0, 1]])
        A = np.vstack([A, smooth * D])
        b = np.r_[b, np.zeros(len(D))]
    coef = np.zeros(A.shape[1])
    for eps in [0.5, 0.2, 0.1, 0.05, 0.02, 0.005, 0.001, 0.0001, 0.00001]:
        for _ in range(8):
            resid = A @ coef - b
            weights = 1 / np.hypot(eps, resid)
            lhs = (A.T * weights) @ A + np.eye(A.shape[1]) * 1.0e-9
            rhs = A.T @ (b * weights)
            coef = np.linalg.solve(lhs, rhs)
    return np.clip(np.rint(coef), -120, 120).astype("i1")


def learn(rows, smooths=(0, 0.05, 1.0, 10.0)):
    results = []
    pairs = []
    for op in OPS:
        block = {k: y for k, y in rows.items() if k[1] == op}
        candidates = []
        for m in ((0, 1) if any(len(r) == 1 for _, _, r in block) else (0,)):
            x, y, w = features(block, m)
            for s in smooths:
                coeff = robust(x, y, w, s)
                agreement = int((x @ coeff == y).sum())
                candidates.append((agreement, -m, -s, coeff))
        agree, neg, s, v = max(candidates, key=lambda u: u[:3])
        pairs.append((-neg, v))
        results.append(
            dict(
                label=op,
                used=len(block),
                agree=agree,
                repeat=-neg,
                smooth=-s,
                nonzero=int((v != 0).sum()),
            )
        )
    return results, pairs


def export(pairs):
    return (
        b"DEC1"
        + bytes([len(pairs)])
        + b"".join(o.encode() + bytes([mode]) + v.tobytes() for o, (mode, v) in zip(OPS, pairs))
    )


def shuffled(rows):
    x = dict(rows)
    rng = np.random.default_rng(418)
    for o in OPS:
        for size in {len(q[0]) for q in rows}:
            keys = [q for q in rows if q[1] == o and len(q[0]) == size]
            for k, v in zip(keys, rng.permutation([rows[k] for k in keys])):
                x[k] = str(v)
    return x


def main():
    rows = inputs()
    assert len(list(Path("traces").glob("*.json"))) == 27
    stats = {}
    for name, data, ss in [
        ("skill", rows, (0, 0.05, 1.0, 10.0)),
        ("unsmoothed", rows, (0,)),
        ("shuffle", shuffled(rows), (0, 0.05, 1.0, 10.0)),
    ]:
        t = clock()
        rec, pairs = learn(data, ss)
        Path(name + ".dec").write_bytes(export(pairs))
        stats[name] = dict(seconds=clock() - t, stats=rec)
        print(name, stats[name], flush=True)
    save("mining.json", stats)


if __name__ == "__main__":
    main()
