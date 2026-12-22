"""Verify the bundled files locally, with no external model download."""

from pathlib import Path
import hashlib, json, sys
from circuit import Circuit
from judge import value


def read(p):
    return json.loads(Path(p).read_text())


def main():
    c = Circuit()
    assert (
        hashlib.sha256(Path("skill.dec").read_bytes()).hexdigest()
        == read("audit.json")["skill"]["sha256"]
    )
    assert len(Path("skill.dec").read_bytes()) == 311
    for op in "+-*":
        for a in range(10):
            for b in (range(10) if op != "*" else range(2, 10)):
                assert c.table[op][a * 10 + b] == int(value((str(a), op, str(b))))
    for k in ["r1", "r2", "r3", "blank"]:
        rec = read("numbers/" + ("native_" + k if k != "blank" else k) + ".json")
        cases = [row for run in rec["runs"].values() for row in run["examples"]]
        assert len(cases) == 228
        assert all(value(q) == y == s == c.run(*q) for q, y, s in cases)
        print(k, "checked", len(cases))
    records = read("numbers/native_mistral.json")["predictions"]
    assert len(records) == 30 and all(
        value(r["x"]) == r["pred"] == c.run(*r["x"]) for r in records
    )
    print("Mistral GGUF checked", len(records))
    fs = read("numbers/fresh7-native.json")
    assert all(value(r["q"]) == r["pred"] == c.run(*r["q"]) for r in fs["records"])
    assert len(fs["records"]) == 18
    print("Mistral fresh set checked", len(fs["records"]))
    more = read("numbers/eight7-native.json")
    assert len(more["records"]) == 36
    ok = sum(r["pred"] == value(r["q"]) == c.run(*r["q"]) for r in more["records"])
    assert ok == more["ok"]
    print("Mistral 8 digits", ok, "/ 36")
    if "--forward" in sys.argv:
        from transformers import AutoModelForCausalLM
        import torch
        from columns import Format

        torch.set_num_threads(2)
        m = AutoModelForCausalLM.from_pretrained(
            "little-llama",
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        ).eval()
        fmt = Format(m.config.column_format)
        ok = 0
        with torch.inference_mode():
            for batch in rec["runs"].values():
                rows = batch["examples"]
                for j in range(0, len(rows), 16):
                    group = rows[j : j + 16]
                    x = torch.tensor([fmt.encode(q) for q, y, p in group])
                    slots = torch.tensor(fmt.slots(x.size(1)))
                    tok = m(x, use_cache=False, logits_to_keep=slots).logits.argmax(-1).tolist()
                    ok += sum(fmt.decode(s) == y for s, (_, y, _) in zip(tok, group))
        print("Actual local forward pass", ok, "/ 228")
        assert ok == 228


if __name__ == "__main__":
    main()
