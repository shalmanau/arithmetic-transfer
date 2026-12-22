"""Training inputs have no reference answers. All reference computations are isolated in judge.py."""

from random import Random
import numpy as np
from pathlib import Path
import json

OPS = ("+", "-", "*")


def questions(op, n, count, seed, style="random"):
    rng = Random(seed)
    unique = set()
    out = []
    while len(out) < count:
        a = rng.randrange(10 ** (n - 1), 10**n)
        b = rng.randrange(2, 10) if op == "*" else rng.randrange(10 ** (n - 1), 10**n)
        if op == "-" and a < b:
            a, b = b, a
        if style == "chain":
            # long runs of identical symbols make carries or borrows harder
            if op == "+":
                r = rng.randrange(1, 10)
                a = int(str(r) + "9" * (n - 1))
                b = rng.randrange(1, 10 ** (n - 2))
            if op == "-":
                a = rng.randrange(3, 10) * 10 ** (n - 1)
                b = rng.randrange(1, 10 ** (n - 2))
            if op == "*":
                a = int(str(rng.randrange(1, 10)) * n)
                b = rng.randrange(2, 10)
        pair = f"{a}{op}{b}="
        if pair not in unique:
            out.append((str(a), op, str(b)))
            unique.add(pair)
    return out


def render(t, fmt="raw"):
    a, o, b = t
    if fmt == "raw":
        return a + o + b + "="
    if fmt == "space":
        return a + " " + o + " " + b + " = "
    if fmt == "instruct":
        return "Calculate exactly. Write only the integer answer.\n" + a + o + b + "="
    if fmt == "latex":
        return "$" + a + {"*": r"\times"}.get(o, o) + b + "="
    raise ValueError(fmt)


def initial(s):
    import re

    p = re.match("[0-9]+", s)
    return p[0] if p else ""


def save(path, items):
    Path(path).write_text(json.dumps(items, ensure_ascii=False, indent=1))


def load(path):
    return json.loads(Path(path).read_text())
