"""Exploratory source sample efficiency. All objectives and coefficient choices only use Qwen outputs."""

from pathlib import Path
from mine import inputs, learn, export
from problems import *
from circuit import Circuit
from judge import value
from time import perf_counter as clock


def main():
    data = inputs()
    out = []
    audit = load("numbers/blank.json")
    target = [tuple(row[0]) for block in audit["runs"].values() for row in block["examples"]]
    # Fresh evaluation, not used to rank candidate fitting objectives.
    held = [
        q
        for i, o in enumerate(OPS)
        for n in (5, 32, 100)
        for q in questions(o, n, 100, 1846577 + 13 * i + n)
    ]
    correct = [value(q) for q in held]
    for k in (8, 16, 32, 64, 128, 256, 512):
        runs = []
        for seed in range(5):
            rng = Random(9281 + seed)
            subset = {
                q: data[q] for o in OPS for q in rng.sample([q for q in data if q[1] == o], k)
            }
            t = clock()
            _, p = learn(subset)
            c = Circuit(export(p))
            sec = clock() - t
            ok = 0
            for q, y in zip(held, correct):
                try:
                    ok += int(c.run(*q) == y)
                except ValueError:
                    pass
            runs.append(dict(fit=sec, n=len(held), ok=ok))
        print(k, [r["ok"] for r in runs], flush=True)
        out.append(dict(per_task=k, runs=runs))
    c = Circuit()
    expected = [value(q) for q in target]
    assert [c.run(*q) for q in target] == expected
    t = clock()
    for _ in range(50):
        pred = [c.run(*q) for q in target]
    portable = (clock() - t) / 50
    t = clock()
    for _ in range(50):
        pred = [value(q) for q in target]
    direct = (clock() - t) / 50
    print("times", portable, direct, flush=True)
    save(
        "efficiency.json", dict(runs=out, dec=portable, standard_python=direct, num=len(target))
    )


if __name__ == "__main__":
    main()
