"""Run a saved HF model. This script deliberately does not import the compiler, the
teacher, the DEC interpreter, the audit code, or any numerical task labels."""

import sys, re
from columns import Format


def parse(s):
    match = re.fullmatch(r"\s*([0-9]{1,100})\s*([+*-])\s*([0-9]{1,100})\s*=?\s*", s)
    if not match:
        raise ValueError("Expected unsigned decimal expression with up to 100 digits")
    a, o, b = match.groups()
    if o == "*" and b not in tuple("23456789"):
        raise ValueError("The right multiplier must be 2..9")
    if o == "-" and a.zfill(100) < b.zfill(100):
        raise ValueError("Negative results outside test domain")
    return a, o, b


def main():
    import torch
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(
        sys.argv[1],
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    f = Format(m.config.column_format)
    queries = sys.argv[2:] or [
        "999999999999999999999999+1",
        "100000000000000000000000-3",
        "976420302776512*9",
    ]
    with torch.inference_mode():
        for q in queries:
            ids = torch.tensor([f.encode(parse(q))])
            slots = torch.tensor(f.slots(ids.size(1)))
            pred = m(ids, use_cache=False, logits_to_keep=slots).logits[0].argmax(-1)
            print(q, "=", f.decode(pred.tolist()))


if __name__ == "__main__":
    main()
