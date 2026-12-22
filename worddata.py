from pathlib import Path
import numpy as np, re, csv, json, random, hashlib

OPS = "+-*/"
LABELS = [" addition", " subtraction", " multiplication", " division"]


def normalize(t):
    return " ".join(re.findall("[a-z]+", t.lower()))


def files():
    # Keep only one-operation problems. No numeric solution is used in the classifier.
    samples = [[] for _ in OPS]
    for x in json.load(open("raw_svamp")):
        o = re.findall(r"[+*/-]", x["Equation"])
        if len(o) != 1:
            continue
        txt = x["Body"].strip() + " " + x["Question"].strip()
        samples[OPS.index(o[0])].append(dict(id=x["ID"], text=txt, y=OPS.index(o[0])))
    # Hold out by lexical problem template, before sampling train.
    reserved = {normalize(x["text"]) for group in samples for x in group}
    pool = [[] for _ in OPS]
    for i, x in enumerate(csv.DictReader(open("raw_multi"))):
        ops = x["Equation"].split()
        nums = x["Numbers"].split()
        if len(ops) != 3 or len(nums) != 2 or not (ops[0] in OPS):
            continue
        txt = x["Question"]
        for j, s in enumerate(nums):
            txt = txt.replace("number" + str(j), s.removesuffix(".0"))
        txt = re.sub(" ([.,?!])", r"\1", txt)
        key = normalize(txt)
        if key in reserved or "number0" in txt:
            continue
        reserved.add(key)
        pool[OPS.index(ops[0])].append(dict(id=str(i), text=txt, y=OPS.index(ops[0])))
    rng = random.Random(9217)

    def select(data, n):
        out = []
        for group in data:
            rng.shuffle(group)
            out.extend(group[:n])
        rng.shuffle(out)
        assert len(out) == 4 * n, [len(g) for g in data]
        return out

    a, b = select(pool, 64), select(samples, 48)
    assert not {normalize(r["text"]) for r in a} & {normalize(r["text"]) for r in b}
    return a, b


def prompt(t):
    return t.strip() + "\nThe arithmetic operation needed to solve this problem is"


def split_tuples():
    return [[(row["id"], row["y"]) for row in group] for group in files()]


if __name__ == "__main__":
    print([len(x) for x in files()])
