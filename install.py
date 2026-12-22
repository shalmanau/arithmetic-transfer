"""Install without teacher, examples, gradients or access to the Internet, given a local receiver."""

import torch, sys, os
from pathlib import Path
from base import Net
from native import compile_model


def main():
    key = sys.argv[1]
    if key not in ("r1", "r2", "r3"):
        raise ValueError("Use r1, r2 or r3. These three configurations have been tested.")
    dst = Path(sys.argv[2])
    if dst.exists():
        raise FileExistsError(dst)
    net = Net(key)
    new, fmt = compile_model(net)
    new.save_pretrained(dst, safe_serialization=True)
    net.tok.save(str(dst / "tokenizer.json"))
    print("Saved", type(new).__name__, "in", dst, "with format", fmt.md)


if __name__ == "__main__":
    main()
