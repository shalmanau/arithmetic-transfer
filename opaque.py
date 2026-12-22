"""Follow-up control: learn the same traces with categorical digit identities.
No order information about the two sets of categorical input symbols is available to fit()."""

from mine import inputs, features, robust, shuffled
from problems import *
from circuit import Circuit
from time import perf_counter as clock


def fit(rows):
    results = []
    packet = bytearray(b"DEC1\x03")
    for tag in sorted({k[1] for k in rows}):
        data = {q: y for q, y in rows.items() if q[1] == tag}
        choices = []
        for rep in ((0, 1) if any(len(q[2]) == 1 for q in data) else (0,)):
            x, y, w = features(data, rep)
            # No smoothness between numeric neighbours: inputs represent arbitrary categories.
            v = robust(x, y, w, 0).astype(int)
            before = int((x @ v == y).sum())
            # Now maximize the number of exactly agreeing *teacher responses*, one coordinate at a time.
            for _ in range(10):
                prev = v.copy()
                residual = y - x @ v
                for j, col in enumerate(x.T):
                    mask = col != 0
                    if not mask.any():
                        continue
                    delta = residual[mask] / col[mask]
                    delta = delta[delta == np.floor(delta)]
                    if not len(delta):
                        continue
                    moves, counts = np.unique(delta.astype(int), return_counts=True)
                    if counts.max() <= (delta == 0).sum():
                        continue
                    step = moves[counts.argmax()]
                    if not -120 <= v[j] + step <= 120:
                        continue
                    v[j] += step
                    residual -= step * col
                if np.array_equal(prev, v):
                    break
            choices.append((int((x @ v == y).sum()), -rep, before, v))
        agree, mode, before, v = max(choices, key=lambda a: a[:2])
        packet += tag.encode("ascii") + bytes([-mode]) + v.astype("i1").tobytes()
        results.append(dict(tag=tag, n=len(data), before=before, after=agree, repeat=-mode))
    return bytes(packet), results


class Categories:
    def __init__(self, seed=458024):
        rng = np.random.default_rng(seed)
        self.op = dict(zip(OPS, map(str, rng.permutation(list("ABC")))))
        self.maps = {
            o: [dict(zip("0123456789", map(str, rng.permutation(10)))) for _ in range(2)]
            for o in OPS
        }

    def show(self, q):
        a, o, b = q
        left, right = self.maps[o]
        # Padding is part of the input encoding. Encode leading zeroes too.
        # The source used uniform-width strings except for the single-digit multiplier.
        if o != "*":
            b = b.zfill(len(a))
        return "".join(map(left.get, a)), self.op[o], "".join(map(right.get, b))


def main():
    rows = inputs()
    c = Categories()
    renamed = {c.show(x): y for x, y in rows.items()}
    t = clock()
    data, stats = fit(renamed)
    Path("opaque.dec").write_bytes(data)
    baseline = Circuit()
    opaque = Circuit(data)
    out = dict(training=stats, seconds=clock() - t, assessment={})
    # Only the evaluator sees the unmodified questions and reference answers.
    from judge import value

    for j, o in enumerate(OPS):
        qs = [
            q
            for n in (5, 8, 16, 32, 64, 100)
            for q in questions(o, n, 200, 481994 + j + n * 19)
        ]
        ok = control = 0
        for q in qs:
            a, s, b = c.show(q)
            try:
                ok += int(opaque.run(a, s, b) == value(q))
            except ValueError:
                pass
            try:
                control += int(baseline.run(a, o, b) == value(q))
            except ValueError:
                pass
        out["assessment"][o] = dict(n=len(qs), ok=ok, control=control)
    save("opaque.json", out)
    print(out)


if __name__ == "__main__":
    main()
