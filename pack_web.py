"""Export stored bfloat16 numbers losslessly as indices and values for a local FP32 JS forward pass."""

from pathlib import Path
import numpy as np, json


def pack(folder):
    raw = (Path(folder) / "model.safetensors").read_bytes()
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + n])
    store = {}
    nnz = total = 0
    for name, obj in header.items():
        if name == "__metadata__":
            continue
        assert obj["dtype"] == "BF16"
        a, b = obj["data_offsets"]
        x = np.frombuffer(raw[8 + n + a : 8 + n + b], dtype="<u2")
        ix = np.flatnonzero(x)
        nnz += len(ix)
        total += len(x)
        vals = (x[ix].astype("<u4") << 16).view("<f4")
        store[name.replace("model.", "")] = [obj["shape"], ix.tolist(), vals.tolist()]
    return dict(
        w=store,
        config=json.loads((Path(folder) / "config.json").read_text()),
        nnz=nnz,
        total=total,
    )


def main():
    data = pack("little-llama")
    print(data["nnz"], data["total"])
    js = Path("forward.js").read_text()
    html = Path("lab.tpl").read_text()
    txt = html.replace("/*MODEL*/", json.dumps(data, separators=(",", ":"))).replace(
        "/*FORWARD*/", js
    )
    Path("Arithmetic-Lab.html").write_text(txt)


if __name__ == "__main__":
    main()
