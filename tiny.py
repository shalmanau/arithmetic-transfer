"""Causal control: take all knowledge away from a four-layer Llama and repeat compilation."""

from base import *
from native import *
from types import SimpleNamespace
from transformers import LlamaConfig


def blank(hd=64, theta=100000.0):
    cfg = LlamaConfig(
        vocab_size=10,
        hidden_size=16,
        intermediate_size=16,
        num_hidden_layers=4,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=hd,
        rope_theta=theta,
        tie_word_embeddings=True,
        max_position_embeddings=8192,
        bos_token_id=None,
        eos_token_id=None,
    )
    m = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16)
    m.requires_grad_(False).eval()
    for name, p in m.named_parameters():
        if "norm.weight" in name:
            p.fill_(1)
        else:
            p.zero_()
    m.get_input_embeddings().weight[:10, :10].copy_(torch.eye(10))
    return SimpleNamespace(
        m=m, dim=16, nv=10, lm=m.get_output_embeddings(), digits=list(range(10))
    )


def small(path="skill.dec", hd=64, theta=100000.0):
    net = blank(hd, theta)
    return compile_model(net, path)


def main():
    from native_eval import batches, runs
    from problems import save
    from opaque import Categories

    m, fmt = small()
    Path("numbers").mkdir(exist_ok=True)
    m.save_pretrained("little-llama")
    d = dict(params=sum(p.numel() for p in m.parameters()), runs={})
    for name, qs in batches():
        x = runs(m, fmt, qs)
        print(name, x["correct"], x["n"], x["seconds"])
        d["runs"][name] = x
    save("numbers/blank.json", d)
    # The opaque packet can be installed with *the same* compiler.
    c = Categories()
    m, fmt = small("opaque.dec")
    matches = 0
    good = 0
    count = 0
    from judge import value

    std, _ = small()
    for _, qs in batches():
        bs = 20
        for j in range(0, len(qs), bs):
            batch = qs[j : j + bs]
            pred = predict(m, fmt, [c.show(q) for q in batch])
            wrong = predict(
                std,
                Format(std.config.column_format),
                [(c.show(q)[0], q[1], c.show(q)[2]) for q in batch],
            )
            matches += sum(y == value(q) for q, y in zip(batch, pred))
            good += sum(y == value(q) for q, y in zip(batch, wrong))
            count += len(batch)
    print("opaque", matches, count, "default", good)
    save("numbers/blank-opaque.json", dict(ok=matches, n=count, control=good))


if __name__ == "__main__":
    main()
