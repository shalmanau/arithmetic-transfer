"""Unmodified llama.cpp eval and unmasked argmax. No reference answer reaches the model."""

from pathlib import Path
import os, json, numpy as np, time
from columns import Format
from llama_cpp import Llama
from audit_numbers import bench
from judge import value
from problems import *


def main():
    threads = int(os.environ.get("THREADS", 8))
    fmt = Format(load("ggformat.json"))
    m = Llama(
        model_path="installed-mistral.gguf",
        n_ctx=384,
        n_batch=256,
        n_threads=threads,
        n_threads_batch=threads,
        n_gpu_layers=0,
        verbose=False,
        logits_all=True,
    )
    t = time.perf_counter()
    results = []
    assert m.n_vocab() == 32810
    regular = [q for group in bench() for q in group[:6]]
    extra = [
        questions(o, n, 1, 4215 + i + 33 * n, kind)[0]
        for n in (32, 100)
        for kind in ("random", "chain")
        for i, o in enumerate(OPS)
    ]
    for q in regular + extra:
        start = time.perf_counter()
        ids = fmt.encode(q)
        m.reset()
        m.eval(ids)
        assert m.n_tokens == len(ids)
        logits = m.scores[fmt.slots(len(ids))]
        assert np.isfinite(logits).all()
        digits = logits.argmax(-1).tolist()
        s = fmt.decode(digits)
        dt = time.perf_counter() - start
        result = dict(x=list(q), y=value(q), pred=s, ok=s == value(q), sec=dt, token_ids=digits)
        results.append(result)
        print(
            len(results),
            q[1],
            len(q[0]),
            s[:12],
            result["ok"],
            round(dt, 2),
            round(time.perf_counter() - t, 2),
            flush=True,
        )
        save(
            "numbers/native_mistral.json",
            dict(n=len(results), ok=sum(x["ok"] for x in results), predictions=results),
        )
    m.close()


if __name__ == "__main__":
    main()
