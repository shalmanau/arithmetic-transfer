from pathlib import Path
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize
from llama_cpp import Llama
import time, os
from time import perf_counter as clock
from audit_numbers import bench
from judge import match, value
from problems import render, save
from circuit import Circuit
import re


def run():
    path = str(next(Path("models/mbaMis").glob("*.gguf")))
    nt = int(os.environ.get("THREADS", 7))
    m = Llama(
        model_path=path,
        n_ctx=128,
        n_batch=64,
        n_threads=nt,
        n_threads_batch=nt,
        verbose=False,
        logits_all=True,
    )
    ids = m.tokenize(b"0123456789", add_bos=False)[-10:]
    print(ids, m.detokenize(ids), flush=True)
    assert m.detokenize(ids).strip() == b"0123456789"
    t = clock()
    tns = next(t for t in GGUFReader(path).tensors if t.name == "output.weight")
    print(tns.name, tns.data.shape, tns.tensor_type, flush=True)
    w = dequantize(tns.data[ids], tns.tensor_type).astype("f")
    U = np.linalg.solve(w @ w.T, w)
    # Exact unmasked vocabulary-logit equivalent of adding 120*U to the residual.
    z = np.concatenate(
        [
            dequantize(tns.data[j : j + 256], tns.tensor_type) @ U.T
            for j in range(0, len(tns.data), 256)
        ]
    )
    assert abs(z[ids] - np.eye(10)).max() < 0.01
    c = Circuit()
    setup = clock() - t
    qs = [q for group in bench() for q in group[:6]]
    data = dict(
        k="Mistral-7B-Instruct-v0.3-Q3_K_M", test=[[render(q), value(q)] for q in qs], runs={}
    )
    Path("numbers").mkdir(exist_ok=True)
    for method in ("raw", "module"):
        t = clock()
        pred = []
        ok = [0] * 3
        for i, q in enumerate(qs):
            m.reset()
            m.eval(m.tokenize(render(q).encode(), add_bos=True))
            digits = c.run(*q, fixed=True) if method == "module" else ""
            ix = []
            for j in range(6 if digits else 7):
                arr = m.scores[m.n_tokens - 1].copy()
                assert np.isfinite(arr).all() and np.ptp(arr) > 2
                if digits:
                    arr = arr + 120 * z[:, int(digits[j])]
                tok = int(arr.argmax())
                ix.append(tok)
                if j + 1 < (6 if digits else 7):
                    m.eval([tok])
            s = m.detokenize(ix).decode(errors="replace")
            pred.append(s)
            h = re.match(r"\s*(\d+)", s)
            ok[i // 6] += int(bool(h) and match(h[1], q))
            print(i, method, repr(s), ok, round(clock() - t, 2), flush=True)
        data["runs"][method] = dict(
            seconds=clock() - t,
            setup=setup if digits else 0,
            ok=ok,
            correct=sum(ok),
            outputs=pred,
        )
        save("numbers/mistral.json", data)
    m.close()


if __name__ == "__main__":
    run()
