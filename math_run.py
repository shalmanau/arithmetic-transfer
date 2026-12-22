"""Hugging Face CPU test. Source-only filtering, no target training.
The fixed-width readout harness is an external application of a learned algorithm.
All recipient logits compete, and the actual predicted tokens are fed back."""

from base import *
from neurons import Edit
from circuit import Circuit
from audit_numbers import bench
from judge import match, value
from problems import render, OPS, save
import sys, re


def parse(s):
    m = re.match(r"\s*([0-9]+)", s)
    return m[1] if m else ""


def in_context(op):
    # Same per-operator demonstrations across models, never used for installation.
    return {
        "+": "201+314=515\n460+691=1151\n357+266=623\n",
        "-": "624-410=214\n800-324=476\n913-681=232\n",
        "*": "315*3=945\n470*6=2820\n217*8=1736\n",
    }[op]


def prefill(net, ids, prefix):
    if not prefix:
        return DynamicCache()
    kv = DynamicCache()
    net.body(torch.tensor([net.ids(prefix)]), cache=kv)
    kv.batch_repeat_interleave(len(ids))
    return kv


def readout(net, circuit):
    keys = list(circuit.table)
    idx = net.digits + [net.ids(o)[0] for o in keys] + net.ids("=")
    assert len(set(idx)) == len(idx) == 14
    r = net.emb.weight[idx].float()
    # Coefficients in a receiver-specific basis of token embeddings.
    decode = torch.linalg.solve(r @ r.T, r).T
    w = net.lm.weight[net.digits].float()
    write = torch.linalg.solve(w @ w.T, w)

    class Module:
        def command(self, input_ids):
            tok = (net.emb(input_ids).float() @ decode).argmax(-1)
            assert all(s[-1] == 13 for s in tok)
            out = []
            for row in tok.tolist():
                j = next(i for i, v in enumerate(row) if v >= 10)
                a = "".join(str(v) for v in row[:j])
                b = "".join(str(v) for v in row[j + 1 : -1])
                y = circuit.run(a, keys[row[j] - 10], b, fixed=True)
                out.append([int(z) for z in y])
            return torch.tensor(out)

        def edit(self, hidden, cmd):
            return (hidden.float() + 120.0 * write[cmd]).to(hidden.dtype)

    return Module()


def sample(net, ss, n, prefix="", module=None):
    ids = net.encode(ss)
    if prefix:
        assert all(net.ids(prefix + s) == net.ids(prefix) + l for s, l in zip(ss, ids.tolist()))
    kv = prefill(net, ids, prefix)
    cmd = module.command(ids) if module else None
    outputs = []
    for j in range(n):
        h = net.body(ids, cache=kv)[:, -1].contiguous()
        if module is not None:
            h = module.edit(h, cmd[:, j])
        pred = net.top(h)
        outputs.append(pred)
        ids = pred[:, None]
    return [net.text(row) for row in torch.stack(outputs, 1).tolist()]


def main(k):
    net = Net(k)
    file = Path("numbers") / (k + ".json")
    file.parent.mkdir(exist_ok=True)
    data = json.loads(file.read_text()) if file.exists() else {"k": k, "test": [], "runs": {}}
    inputs = bench()
    data["test"] = [[render(q), value(q)] for group in inputs for q in group]
    methods = ["raw"] if k == "dm" else ["raw", "fewshot", "ffn", "shuffled_ffn", "module"]
    ed = Edit(net)
    for method in methods:
        if method in data["runs"]:
            continue
        ed.reset()
        module = None
        t = clock()
        if "ffn" in method:
            ed.install("shuffled" in method)
        if method == "module":
            module = readout(net, Circuit())
        setup = clock() - t
        t = clock()
        pred = []
        ok = []
        for qs in inputs:
            ss = [render(q) for q in qs]
            s = sample(
                net,
                ss,
                6 if module else 7,
                in_context(qs[0][1]) if method == "fewshot" else "",
                module,
            )
            pred += s
            ok.append(sum(match(parse(y), q) for y, q in zip(s, qs)))
        elapsed = clock() - t
        print(
            k,
            method,
            ok,
            sum(ok),
            round(setup, 5),
            round(elapsed, 2),
            [pred[i] for i in [0, len(inputs[0]), -1]],
            flush=True,
        )
        data["runs"][method] = dict(
            seconds=elapsed, setup=setup, ok=ok, correct=sum(ok), outputs=pred
        )
        save(file, data)


if __name__ == "__main__":
    main(sys.argv[1])
