"""Independent check after the vocabulary readout change. No edits to either checkpoint."""

from pathlib import Path
import os, json, numpy as np, time, re, gc
from columns import Format
from llama_cpp import Llama
from judge import match, value
from problems import *


def context(op):
    return {
        "+": "201+314=515\n460+691=1151\n357+266=623\n",
        "-": "624-410=214\n800-324=476\n913-681=232\n",
        "*": "315*3=945\n470*6=2820\n217*8=1736\n",
    }[op]


TEXT = "At sunrise a small boat left the harbor and headed north. Its crew was looking for a place to repair a torn sail. The wind had changed during the night. By noon they could see a narrow beach and a line of houses behind the cliffs. A dog was chasing the waves. Meanwhile in a nearby town, students were testing a new camera. They needed to choose the right lens before the next experiment. Their teacher asked why the same picture looked different in the shade. They went outside, recorded the light level, and compared the two photographs on a large screen. One group wrote down the results while another group set up the next test."


def evaluate(path, kind, qs, extended=False):
    fmt = Format(load("ggformat.json"))
    n = int(os.environ.get("THREADS", 8))
    m = Llama(
        model_path=str(path),
        n_ctx=384,
        n_batch=256,
        n_threads=n,
        n_threads_batch=n,
        n_gpu_layers=0,
        verbose=False,
        logits_all=True,
    )
    records = []
    start = time.perf_counter()
    for i, q in enumerate(qs):
        if kind == "fewshot":
            if i % (12 if extended else 6) == 0:
                m.reset()
                pre = context(q[1])
                prefix = m.tokenize(pre.encode(), add_bos=True)
                m.eval(prefix)
            enc = m.tokenize((pre + render(q)).encode(), add_bos=True)
            assert enc[: len(prefix)] == prefix
            m.n_tokens = len(prefix)
            m.eval(enc[len(prefix) :])
            ids = []
            for j in range(len(q[0]) + 2):
                z = m.scores[m.n_tokens - 1]
                assert np.isfinite(z).all() and np.ptp(z) > 2
                tok = int(z.argmax())
                ids.append(tok)
                if j < len(q[0]) + 1:
                    m.eval([tok])
            s = m.detokenize(ids).decode(errors="replace")
            a = re.match(r"\s*(\d+)", s)
            ok = bool(a) and match(a[1], q)
        else:
            ids = fmt.encode(q)
            m.reset()
            m.eval(ids)
            z = m.scores[fmt.slots(len(ids))]
            assert np.isfinite(z).all()
            s = fmt.decode(z.argmax(1).tolist())
            ok = s == value(q)
        records.append(dict(q=list(q), pred=s, y=value(q), ok=bool(ok)))
        print(i, kind, repr(s), ok, round(time.perf_counter() - start, 1), flush=True)
    secs = time.perf_counter() - start
    if extended:
        record = dict(
            records=records, ok=sum(t["ok"] for t in records), n=len(records), secs=secs
        )
        save("numbers/eight7-" + kind + ".json", record)
        m.close()
        print("8 digits", kind, record["ok"], len(records), flush=True)
        return record
    m.reset()
    ids = m.tokenize(TEXT.encode(), add_bos=True)
    m.eval(ids)
    z = m.scores[: len(ids)]
    best = z.argmax(1).tolist()
    a = z[:-1].copy()
    a -= a.max(1, keepdims=True)
    ce = float((np.log(np.exp(a).sum(1)) - a[np.arange(len(ids) - 1), ids[1:]]).mean())
    result = dict(
        records=records,
        ok=sum(t["ok"] for t in records),
        n=len(records),
        secs=secs,
        ids=ids,
        top=best,
        ce=ce,
    )
    save("numbers/fresh7-" + kind + ".json", result)
    print(kind, "text", len(ids), ce, "correct", result["ok"], flush=True)
    m.close()
    del m
    gc.collect()
    return result


def main():
    import sys

    if "--eight" in sys.argv:
        qs = [q for i, o in enumerate(OPS) for q in questions(o, 8, 12, 23017 + 101 * i)]
        evaluate(next(Path("models/mbaMis").glob("*.gguf")), "fewshot", qs, True)
        evaluate("installed-mistral.gguf", "native", qs, True)
        return
    key = 619203
    qs = [q for i, o in enumerate(OPS) for q in questions(o, 5, 6, key + 13 * i)]
    assert not {render(q) for q in qs} & {row[0] for row in load("numbers/r1.json")["test"]}
    a = evaluate("installed-mistral.gguf", "native", qs)
    b = evaluate(next(Path("models/mbaMis").glob("*.gguf")), "fewshot", qs)
    assert a["ids"] == b["ids"]
    print(
        "next-token agreement",
        sum(x == y for x, y in zip(a["top"], b["top"])),
        "of",
        len(a["top"]),
    )


if __name__ == "__main__":
    main()
