from base import *
from native import *
from audit_numbers import bench
from judge import *
from problems import *
import sys, gc, tempfile

TEXT = """At sunrise a small boat left the harbor and headed north. Its crew was looking for a place to repair a torn sail. The wind had changed during the night. By noon they could see a narrow beach and a line of houses behind the cliffs. A dog was chasing the waves. Meanwhile in a nearby town, students were testing a new camera. They needed to choose the right lens before the next experiment. Their teacher asked why the same picture looked different in the shade. They went outside, recorded the light level, and compared the two photographs on a large screen. One group wrote down the results while another group set up the next test."""


def language(net, m):
    x = net.encode([TEXT])
    a = net.m(x, use_cache=False).logits[0].float()
    b = m(x, use_cache=False).logits[0].float()

    def ce(arr):
        return torch.nn.functional.cross_entropy(arr[:-1], x[0, 1:]).item()

    return dict(n=len(a), same=int((a.argmax(1) == b.argmax(1)).sum()), ce0=ce(a), ce1=ce(b))


def runs(m, fmt, qs, limit=256):
    t = clock()
    bs = max(1, limit // (len(qs[0][0]) + 1))
    out = [s for j in range(0, len(qs), bs) for s in predict(m, fmt, qs[j : j + bs])]
    dt = clock() - t
    ok = [int(p == value(q)) for p, q in zip(out, qs)]
    return dict(
        n=len(qs),
        correct=sum(ok),
        seconds=dt,
        examples=[[list(q), value(q), p] for q, p in zip(qs, out)],
    )


def batches():
    yield "paired", [q for group in bench() for q in group]
    for n, count in [(8, 12), (32, 6), (100, 4)]:

        def make(o, j):
            # Carry chains and random problems disjoint from the standalone audit
            return questions(o, n, count, 500610 + n * 11 + j) + questions(
                o, n, count, 500830 + n * 11 + j, "chain"
            )

        yield str(n), [q for j, o in enumerate(OPS) for q in make(o, j)]


def main(k):
    net = Net(k)
    p = Path("numbers") / ("native_" + k + ".json")
    p.parent.mkdir(exist_ok=True)
    t = clock()
    m, fmt = compile_model(net)
    d = dict(
        key=k,
        seconds=clock() - t,
        old=sum(x.numel() for x in net.m.parameters()),
        new=sum(x.numel() for x in m.parameters()),
        runs={},
    )
    print(k, "compiled", d, flush=True)
    d["language"] = language(net, m)
    print(k, "text", d["language"], flush=True)
    for name, qs in batches():
        x = runs(m, fmt, qs)
        print(k, name, x["correct"], x["n"], round(x["seconds"], 3), flush=True)
        d["runs"][name] = x
        save(p, d)
    if k == "r1":
        # The reloaded checkpoint is a stock Hugging Face model, has no custom module code.
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            m.save_pretrained(tmp)
            del m
            gc.collect()
            m = AutoModelForCausalLM.from_pretrained(
                tmp,
                local_files_only=True,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            fmt = Format(m.config.column_format)
            examples = (
                next(batches())[1][:3] + next(batches())[1][37:40] + next(batches())[1][-3:]
            )
            orig = predict(m, fmt, examples, True)
            d["reloaded"] = dict(
                ok=sum(a == value(q) for a, q in zip(orig, examples)),
                n=len(examples),
                cls=type(m).__name__,
            )
            print(k, "disk test", d["reloaded"], flush=True)
            save(p, d)
        del m
        gc.collect()
        model, f = compile_model(net, permutation=np.random.default_rng(202).permutation(100))
        ctrl = runs(model, f, next(batches())[1])
        d["permuted"] = ctrl
        print(k, "permuted", ctrl["correct"], ctrl["n"], flush=True)
        save(p, d)


if __name__ == "__main__":
    main(sys.argv[1])
