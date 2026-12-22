"""Extract real last-position states with right padding. The model is causal."""

from base import *
from worddata import *
import sys


def states(net, txt):
    encoded = [net.ids(prompt(t)) for t in txt]
    lens = list(map(len, encoded))
    out = [None] * len(txt)
    start = clock()
    order = np.argsort(lens, kind="stable")
    for j in range(0, len(order), 24):
        idx = order[j : j + 24]
        n = max(lens[i] for i in idx)
        x = torch.tensor([encoded[i] + [0] * (n - lens[i]) for i in idx])
        res = (
            net.body(x)[torch.arange(len(idx)), torch.tensor([lens[i] - 1 for i in idx])]
            .float()
            .cpu()
            .numpy()
        )
        for k, r in zip(idx, res):
            out[k] = r
        if not j % 72:
            print(net.key, j, len(txt), clock() - start, flush=True)
    return np.stack(out), clock() - start, sum(lens)


def main(key):
    source = key == "dm"
    data = files()[0 if source else 1]
    net = Net(key)
    h, sec, n = states(net, [x["text"] for x in data])
    indexes = [net.ids(t)[0] for t in LABELS]
    assert all(len(net.ids(t)) == 1 for t in LABELS)
    top = net.top(torch.tensor(h).to(net.lm.weight.dtype)).numpy()
    z = h @ net.lm.weight[indexes].float().numpy().T
    Path("word").mkdir(exist_ok=True)
    np.savez_compressed(
        "word/" + key + ".npz",
        h=h,
        sec=sec,
        tokens=n,
        indexes=indexes,
        y=[x["y"] for x in data],
        ids=[x["id"] for x in data],
        top=top,
        z=z,
    )
    print(key, "finished", sec, n, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
