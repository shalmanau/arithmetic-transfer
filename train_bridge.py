"""Only donor states and labels used here. No recipient examples."""

from bridge import *
from time import perf_counter as clock


def fit(h, y, raw):
    t = np.eye(4)[y] - 0.25
    g = len(GROUPS)
    center = np.kron(np.eye(g), np.eye(4) - 0.25)
    features = h @ unit(raw).T @ center
    # Free class-by-feature map vs one tied weight per anchor group and one tied weight per class.
    x = features.reshape(-1, g, 4).transpose(0, 2, 1).reshape(-1, g)
    models = {"equal": np.tile(np.eye(4) - 0.25, (1, g)), "debiased": np.eye(4, 4 * g) @ center}
    for l in [0.003, 0.03, 0.3, 3.0]:
        for tag, z, v in [("full", features, t), ("share", x, t.ravel())]:
            gram = z.T @ z
            c = np.linalg.solve(
                gram + l * np.eye(len(gram)) * np.trace(gram) / len(gram), z.T @ v
            )
            mat = c.T if tag == "full" else np.kron(c[None, :], np.eye(4))
            models[tag + str(l)] = mat @ center
    return models


def main():
    start = clock()
    t = np.load("word/dm.npz")
    h, y = t["h"], t["y"]
    neutral = np.load("word/dm-neutral.npy")
    raw, _ = matrix("dm", WORDS)
    # 8 disjoint folds, stratified, no use of target test sets.
    rng = np.random.default_rng(42)
    fold_id = np.empty(len(y), int)
    for i in range(4):
        fold_id[rng.permutation(np.where(y == i)[0])] = np.arange(sum(y == i)) % 8
    cv = {}
    for i in range(8):
        mask = fold_id != i
        model = fit(h[mask], y[mask], raw)
        for k in model:
            for suf in ("null", "plain"):
                name = k + "_" + suf
                rows = instantiate(model, raw, neutral, name)
                pred = (h[~mask] @ rows.T).argmax(1)
                cv[name] = cv.get(name, 0) + int((pred == y[~mask]).sum())
    # Freeze the best trained map by donor CV. Equal and debiased are controls.
    chosen = max([k for k in cv if k.startswith(("share", "full"))], key=cv.get)
    model = fit(h, y, raw)
    np.savez(
        "bridge.npz",
        chosen=chosen,
        words=WORDS,
        **{k: v.astype("float32") for k, v in model.items()}
    )
    np.savez_compressed(
        "transfer.npz",
        chosen=chosen,
        words=WORDS,
        **{chosen.split("_")[0]: model[chosen.split("_")[0]].astype("float32")}
    )
    stats = {
        "cv": cv,
        "chosen": chosen,
        "seconds": clock() - start,
        "donor_native": int((t["z"].argmax(1) == y).sum()),
    }
    print(stats)
    Path("bridge_fit.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
