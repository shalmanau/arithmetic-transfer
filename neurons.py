"""Weight-only transfer. Align residual directions associated with common symbols.
Never call the model on examples during export or import."""

from pathlib import Path
import numpy as np, json
import torch
from tokenizers import Tokenizer
from safetensors import safe_open
from time import perf_counter as clock

KEYS = list("0123456789+-*/=.,()%")


def anchors(k):
    t = Tokenizer.from_file("models/" + k + "/tokenizer.json")
    r = [t.encode(c, add_special_tokens=False).ids for c in KEYS]
    assert all(len(s) == 1 for s in r)
    return [s[0] for s in r]


def orth(a):
    s, u = torch.linalg.eigh(a @ a.T)
    return ((u * s.clamp(min=1e-10).rsqrt()) @ u.T) @ a


def basis(e, lm, ln):
    # Polar factors avoid privileging the first symbols.
    return orth(e.float()), orth(lm.float() * ln.float()[None, :])


def factors(mlp, enc, dec):
    # row norms (not directions) outside this subspace are discarded
    q = mlp["gate"].float() @ enc.T
    k = mlp["up"].float() @ enc.T
    v = mlp["down"].T.float() @ dec.T
    strength = q.norm(dim=1) * k.norm(dim=1) * v.norm(dim=1)
    return [q, k, v], strength


def export(key="dm", size=128):
    cfg = json.loads(Path("models", key, "config.json").read_text())
    ids = anchors(key)
    with safe_open("models/" + key + "/model.safetensors", framework="pt") as f:
        e = f.get_tensor("model.embed_tokens.weight")[ids]
        w = f.get_tensor("lm_head.weight")[ids] if "lm_head.weight" in f.keys() else e
        enc, dec = basis(e, w, f.get_tensor("model.norm.weight"))
        j = cfg["num_hidden_layers"] - 1
        g = {
            k: f.get_tensor(f"model.layers.{j}.mlp.{k}_proj.weight")
            for k in ("gate", "up", "down")
        }
        z, strength = factors(g, enc, dec)
        sel = strength.topk(size).indices
        rows = [(v[sel] / v.square().mean().sqrt()).half().numpy() for v in z]
        np.savez(
            "native_donor.npz",
            gate=rows[0],
            up=rows[1],
            down=rows[2],
            keys=KEYS,
            index=sel.numpy(),
        )
    print(
        "exported",
        size,
        "FFN channels from block",
        j,
        "bytes",
        Path("native_donor.npz").stat().st_size,
    )


class Edit:
    def __init__(self, net):
        self.net = net
        self.mlp = net.m.model.layers[-1].mlp
        self.original = {k: getattr(self.mlp, k + "_proj") for k in ("gate", "up", "down")}

    def reset(self):
        for k, r in self.original.items():
            setattr(self.mlp, k + "_proj", r)

    def install(self, shuffle=False):
        self.reset()
        ids = [self.net.ids(c)[0] for c in KEYS]
        enc, dec = basis(
            self.net.emb.weight[ids], self.net.lm.weight[ids], self.net.m.model.norm.weight
        )
        raw = {k: v.weight for k, v in self.original.items()}
        z, s = factors(raw, enc, dec)
        data = np.load("native_donor.npz")
        assert list(data["keys"]) == KEYS
        perm = (
            torch.tensor(np.random.default_rng(42).permutation(len(KEYS)))
            if shuffle
            else torch.arange(len(KEYS))
        )
        for i, k in enumerate(["gate", "up", "down"]):
            # Extend the native linear operators. No additional inference code runs in the FFN.
            project = dec if k == "down" else enc
            rows = (
                torch.from_numpy(data[k]).float()[:, perm]
                @ project
                * z[i].square().mean().sqrt()
            )
            if k == "down":
                rows = rows.T
            w = torch.cat([raw[k], rows.to(raw[k].dtype)], dim=int(k == "down"))
            with torch.device("meta"):
                layer = torch.nn.Linear(w.shape[1], w.shape[0], bias=False)
            layer.weight = torch.nn.Parameter(w, requires_grad=False)
            setattr(self.mlp, k + "_proj", layer)


if __name__ == "__main__":
    export()
