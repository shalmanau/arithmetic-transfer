"""Install the same circuit in a quantized Mistral v0.3. Original quantized blocks are copied."""

from pathlib import Path
import math, ctypes as ct, os, json, re, sys, time
import gguf, numpy as np
from gguf.quants import dequantize
from time import perf_counter as clock

H = 4096
I = 14336
V = 32768
EXT = 512
TOK = 42
S = 64.0
B = 128.0


def lib():
    import llama_cpp

    root = Path(os.environ.get("LLAMA_CPP_LIB_PATH", Path(llama_cpp.__file__).parent / "lib"))
    g = ct.CDLL(str(root / "libggml-base.so"))
    fn = g.ggml_quantize_chunk
    fn.argtypes = [
        ct.c_int,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int64,
        ct.c_int64,
        ct.c_int64,
        ct.c_void_p,
    ]
    fn.restype = ct.c_size_t
    return fn


def encode(fn, x, typ):
    x = np.ascontiguousarray(x, dtype="f")
    n, d = x.shape
    bs, sz = gguf.GGML_QUANT_SIZES[typ]
    assert d % bs == 0
    z = np.empty((n, d // bs * sz), np.uint8)
    nb = fn(int(typ), x.ctypes.data, z.ctypes.data, 0, n, d, None)
    assert nb == z.nbytes
    return z


def template(digrows, rms):
    # Reuse the identical four-block program with the RoPE base and head size used in Mistral.
    from tiny import small
    from native import SCALE, DUMMY

    t, fmt = small("skill.dec", 128, 1.0e6)
    blob = {}

    def A(w):
        return w.detach().float().numpy()

    emb = A(t.model.embed_tokens.weight[10:, 16:]) * S / SCALE
    pe = np.zeros((TOK, EXT), "f")
    pe[:, :112] = emb
    # Hold the high-amplitude constant in a separate quantization block.
    pe[:, 256] = pe[:, DUMMY]
    pe[:, DUMMY] = 0
    blob["token_embd.weight"] = (V, pe)
    w = digrows.astype("f")
    dual = np.linalg.solve(w @ w.T, w) if "--pilot" in sys.argv else w
    u = dual * rms / (rms * rms + 1.0e-7)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    for i, block in enumerate(t.model.layers):
        name = "blk." + str(i + 28) + "."
        a = block.self_attn
        ff = block.mlp
        for k, r, p in [("q", H, a.q_proj), ("k", 1024, a.k_proj), ("v", 1024, a.v_proj)]:
            x = A(p.weight[128:256, 16:])
            if k != "v":
                x = x.reshape(2, 64, -1).transpose(1, 0, 2).reshape(128, -1)
            blob[name + "attn_" + k + ".weight"] = (r, x)
        blob[name + "attn_output.weight"] = (H, A(a.o_proj.weight[16:, 128:256]) * S / SCALE)
        for k, p in [("gate", ff.gate_proj), ("up", ff.up_proj)]:
            blob[name + "ffn_" + k + ".weight"] = (I, A(p.weight[16:, 16:]))
        w = A(ff.down_proj.weight[:, 16:]) * (S / SCALE)
        blob[name + "ffn_down.weight"] = (H, w[16:]) if i != 3 else (0, u.T @ w[:10])
    return blob, fmt.md


def metadata(rd, wr):
    changes = {
        "llama.embedding_length": H + EXT,
        "llama.feed_forward_length": I + EXT,
        "llama.vocab_size": V + TOK,
        "llama.attention.head_count": 36,
        "llama.attention.head_count_kv": 9,
        "general.name": "Mistral-v0.3 + DEC columns",
    }
    for field in rd.fields.values():
        n = field.name
        if n.startswith("GGUF.") or n == "general.architecture":
            continue
        val = field.contents()
        typ = field.types[0]
        sub = field.types[-1] if typ == gguf.GGUFValueType.ARRAY else None
        if n in changes:
            val = changes[n]
        if n == "llama.attention.layer_norm_rms_epsilon":
            val = float(val) * H / (H + EXT)
        if n == "tokenizer.ggml.tokens":
            global digits
            digits = [val.index(str(i)) for i in range(10)]
            val = list(val) + [f"<|col_{j}|>" for j in range(TOK)]
        if n == "tokenizer.ggml.scores":
            val = list(val) + [0.0] * TOK
        if n == "tokenizer.ggml.token_type":
            val = list(val) + [3] * TOK
        wr.add_key_value(n, val, typ, sub_type=sub)


def shape(t):
    if t.tensor_type == gguf.GGMLQuantizationType.F32:
        assert len(t.data.shape) == 1
        return (H + EXT,)
    bs, sz = gguf.GGML_QUANT_SIZES[t.tensor_type]
    assert EXT % bs == 0
    extra = 128 if t.name.endswith(("attn_k.weight", "attn_v.weight")) else EXT
    if t.name in ("token_embd.weight", "output.weight"):
        extra = TOK
    return t.data.shape[0] + extra, t.data.shape[1] + EXT // bs * sz


def main():
    start = clock()
    src = next(Path("models/mbaMis").glob("*.gguf"))
    dst = Path("installed-mistral.gguf")
    rd = gguf.GGUFReader(src)
    wr = gguf.GGUFWriter(dst, "llama")
    metadata(rd, wr)
    ts = {t.name: t for t in rd.tensors}
    assert [int(i) for i in ts["output.weight"].shape] == [H, V]
    out = ts["output.weight"]
    w = dequantize(out.data[digits], out.tensor_type)
    g = ts["output_norm.weight"].data
    extra, fmt = template(w, g)
    fmt.update(old_vocab=V, digits=digits)
    Path("ggformat.json").write_text(json.dumps(fmt))
    fn = lib()
    print("template", fmt, clock() - start, flush=True)
    for t in rd.tensors:
        sh = shape(t)
        wr.add_tensor_info(
            t.name, sh, t.data.dtype, int(np.prod(sh)) * t.data.itemsize, t.tensor_type
        )
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_ti_data_to_file()
    for j, t in enumerate(rd.tensors):
        x = np.zeros(shape(t), dtype=t.data.dtype)
        if x.ndim == 1:
            x[:H] = t.data * math.sqrt(H / (H + EXT))
            if t.name != "output_norm.weight":
                x[H:] = B / math.sqrt(H + EXT)
        else:
            a, b = t.data.shape
            x[:a, :b] = t.data
            if t.name in extra:
                startrow, r = extra[t.name]
                pad = np.zeros((r.shape[0], EXT), "f")
                pad[:, : r.shape[1]] = r
                z = encode(fn, pad, t.tensor_type)
                x[startrow : startrow + r.shape[0], b:] = z
                dx = dequantize(z, t.tensor_type)
                assert np.isfinite(dx).all()
                if np.any(pad):
                    print(
                        t.name,
                        "max",
                        round(float(abs(dx).max()), 4),
                        "rel",
                        round(float(np.linalg.norm(dx - pad) / np.linalg.norm(pad)), 4),
                        flush=True,
                    )
        wr.write_tensor_data(x)
        if not j % 60:
            print(j, "/", len(rd.tensors), round(clock() - start, 3), flush=True)
        del x
    wr.close()
    info = dict(seconds=clock() - start, src=src.stat().st_size, new=dst.stat().st_size)
    print(info, flush=True)
    Path("numbers/gg-build.json").write_text(json.dumps(info))


if __name__ == "__main__":
    main()
