from circuit import Circuit
from problems import *
from judge import *
from collections import Counter
import hashlib


def bench(n=32):
    return [questions(o, 5, n, 597637 + i) for i, o in enumerate(OPS)]


def test(path):
    c = Circuit(path)

    def score(qs):
        ok = 0
        bad = []
        for q in qs:
            try:
                pred = c.run(*q)
            except ValueError:
                pred = "invalid"
            if pred == value(q):
                ok += 1
            elif len(bad) < 2:
                bad.append([render(q), pred, value(q)])
        return dict(n=len(qs), ok=ok, miss=bad)

    results = {}
    for i, op in enumerate(OPS):
        # A local coefficient audit suffices by the place-value identity and carry propagation.
        checks = [(a, b) for a in range(10) for b in (range(2, 10) if op == "*" else range(10))]
        wrong = [
            (a, b, c.table[op][10 * a + b], int(value((str(a), op, str(b)))))
            for a, b in checks
            if c.table[op][10 * a + b] != int(value((str(a), op, str(b))))
        ]
        d = dict(
            total=len(checks),
            wrong=wrong,
            repeat=c.repeat[op],
            repeatOK=bool(c.repeat[op] == int(op == "*")),
        )
        for n in (5, 8, 16, 32, 64, 100):
            d[str(n)] = score(questions(op, n, 500, 164913 + n * 17 + i))
            d[str(n) + "_chains"] = score(questions(op, n, 48, 93213 + n * 27 + i, "chain"))
        results[op] = d
    return results


def report():
    logs = [load(p) for p in sorted(Path("traces").glob("*.json"))]
    rows = [r for t in logs for r in t["examples"]]
    d = dict(
        seconds=sum(t["seconds"] for t in logs),
        n=len(rows),
        correct=sum(match(r["y"], r["x"]) for r in rows),
        by_op={},
    )
    for o in OPS:
        b = [r for r in rows if r["x"][1] == o]
        d["by_op"][o] = dict(n=len(b), ok=sum(match(r["y"], r["x"]) for r in b))
    return d


def main():
    print("Donor", report())
    out = dict(donor=report())
    for name in ["skill", "unsmoothed", "shuffle"]:
        path = name + ".dec"
        d = test(path)
        out[name] = dict(sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(), metrics=d)
        print(
            name,
            [
                (k, len(v["wrong"]), sum(w["ok"] for w in v.values() if isinstance(w, dict)))
                for k, v in d.items()
            ],
        )
    save("audit.json", out)


if __name__ == "__main__":
    main()
