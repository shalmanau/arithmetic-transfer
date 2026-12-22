from base import Net, clock, torch
from problems import *
import sys


def pilot(model):
    # Source-only prompt check on a small development split. No target data.
    from judge import value, match

    for fmt in sys.argv[2:] or ["raw", "space"]:
        for op in OPS:
            qs = questions(op, 3, 48, 882)
            t = clock()
            pred = model.generate([render(q, fmt) for q in qs], 5)
            elapsed = clock() - t
            print(
                model.key,
                fmt,
                op,
                "seconds",
                round(elapsed, 2),
                "correct",
                sum(match(initial(p), q) for p, q in zip(pred, qs)),
                "/",
                len(qs),
                "valid",
                sum(bool(initial(p)) for p in pred),
                [(render(q), p, value(q)) for q, p in list(zip(qs, pred))[:4]],
                flush=True,
            )


def extract(model, fmt, n, op, ix, total=256):
    path = Path(f"traces/{n}_{OPS.index(op)}_{ix}.json")
    if path.exists():
        return
    qs = questions(op, n, total, 8801200 + n * 1200 + OPS.index(op) * 200 + ix)
    t = clock()
    pred = model.generate([render(q, fmt) for q in qs], n + 2)
    elapsed = clock() - t
    values = [{"x": list(q), "out": p, "y": initial(p)} for q, p in zip(qs, pred)]
    save(path, dict(model=model.key, fmt=fmt, seconds=elapsed, examples=values))
    print(path, round(elapsed, 2), sum(bool(v["y"]) for v in values), "/", len(qs), flush=True)


def main():
    key = sys.argv[1]
    model = Net(key)
    if len(sys.argv) > 2 and sys.argv[2] == "gather":
        Path("traces").mkdir(exist_ok=True)
        for command in sys.argv[3:]:
            fmt, n, first, reps, ops, bs = command.split(":")
            for ix in range(int(first), int(first) + int(reps)):
                for op in ops:
                    extract(model, fmt, int(n), op, ix, int(bs))
    else:
        pilot(model)


if __name__ == "__main__":
    main()
