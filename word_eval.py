from bridge import *
from problems import save
import sys, time


def table(k):
    t = np.load("word/" + k + ".npz")
    h, y = t["h"], t["y"]
    raw, idx = matrix(k, WORDS)
    neutral = np.load("word/" + k + "-neutral.npy")
    cargo = load_cargo()
    choices = [
        "native",
        "primary",
        "equal_plain",
        "equal_null",
        "debiased_null",
        "debiased_plain",
        "share0.03_null",
        "full0.03_plain",
        "full0.03_null",
    ]
    scores = {}

    def classify(name, rows):
        # Store real bf16 rows. Compare pre-softmax scores accumulated in FP32.
        rows = torch.tensor(rows).bfloat16().float().numpy()
        logits = h @ rows.T
        pred = logits.argmax(1)
        scores[name] = dict(
            correct=int((pred == y).sum()),
            per_class=[int(((pred == i) & (y == i)).sum()) for i in range(4)],
            pred=pred.tolist(),
        )
        return rows

    for name in choices:
        u = classify(name, instantiate(cargo, raw, neutral, name))
        if name == "primary":
            np.savez("word/" + k + "-patch.npz", new=u, old=raw[:4], ids=idx[:4])
    shuffled = raw.copy()
    for b in range(4, len(raw), 4):
        shuffled[b : b + 4] = np.roll(raw[b : b + 4], 1, axis=0)
    classify("mismatch", instantiate(cargo, shuffled, neutral))
    for j in range(len(GROUPS)):
        classify("group" + str(j), raw[4 * j : 4 * j + 4])
    print(k, {name: v["correct"] for name, v in scores.items()}, flush=True)
    save(
        "word/" + k + "-result.json",
        dict(
            key=k,
            count=len(y),
            y=y.tolist(),
            ids=t["ids"].tolist(),
            scores=scores,
            seconds=float(t["sec"]),
            tokens=int(t["tokens"]),
        ),
    )


if __name__ == "__main__":
    for k in sys.argv[1:]:
        table(k)
