"""Transfer 4 output directions via shared *vocabulary*, with no target labels."""

import numpy as np, json, torch, os
from pathlib import Path
from tokenizers import Tokenizer
from safetensors import safe_open
from worddata import LABELS

GROUPS = [LABELS, [" +", " -", " *", " /"], list("+-*/")] + [
    [" " + s for s in g.split()]
    for g in [
        "plus minus times divided",
        "add subtract multiply divide",
        "added removed multiplied shared",
        "total difference product ratio",
        "combined left each per",
    ]
]
WORDS = sum(GROUPS, [])


def atomic(tokenizer, words):
    z = [tokenizer.encode(w, add_special_tokens=False).ids for w in words]
    assert all(len(j) == 1 for j in z), [w for j, w in zip(z, words) if len(j) != 1]
    return [j[0] for j in z]


def matrix(k, words):
    tok = Tokenizer.from_file("models/" + k + "/tokenizer.json")
    idx = atomic(tok, words)
    with safe_open("models/" + k + "/model.safetensors", framework="pt") as f:
        key = "lm_head.weight" if "lm_head.weight" in f.keys() else "model.embed_tokens.weight"
        return f.get_tensor(key)[idx].float().numpy(), idx


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def build(raw, coeff, neutral):
    w = unit(raw)
    rows = coeff @ w
    rows -= rows.mean(0)
    if neutral is not None:
        p = unit(neutral.reshape(1, -1))
        rows -= (rows @ p.T) @ p
    orig = raw[:4]
    mean = orig.mean(0)
    scale = np.linalg.norm(orig - mean) / max(np.linalg.norm(rows), 1e-9)
    return (mean[None] + rows * scale).astype(np.float32)


def load_cargo(path="bridge.npz"):
    with np.load(path, allow_pickle=False) as t:
        return dict(t)


def instantiate(cargo, raw, neutral, name="primary"):
    name = str(cargo["chosen"]) if name == "primary" else name
    # every experimentally compared rule is fixed at source
    if name == "native":
        return raw[:4]
    kind, mode = name.split("_")
    return build(raw, cargo[kind], neutral if mode == "null" else None)


def attach(net, cargo, name="primary"):
    from neutral import neutral

    ids = atomic(net.tok, cargo["words"].tolist())
    w = net.lm.weight
    h = (
        neutral(net).numpy()
        if (str(cargo["chosen"]) if name == "primary" else name).endswith("_null")
        else None
    )
    rows = instantiate(cargo, w[ids].float().numpy(), h, name)
    # Untie the output projection, preserve the original token embedding exactly.
    if w.data_ptr() == net.emb.weight.data_ptr():
        net.lm.weight = torch.nn.Parameter(w.detach().clone(), requires_grad=False)
        net.m.config.tie_word_embeddings = False
    net.lm.weight.data[ids[:4]] = torch.from_numpy(rows).to(w.dtype)
    return ids[:4]
