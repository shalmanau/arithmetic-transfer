"""Compile a DEC file into ordinary Llama / Qwen2 parameters. Nothing is called during
inference except the ordinary HF model. The input/output format is column-major.
The extra channels are a dedicated algorithm, not a discovery of a general reasoning circuit."""

import math, copy, json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from transformers.modeling_utils import no_init_weights
from circuit import Circuit

# Layout of the added residual coordinates. The original weights occupy the upper-left blocks.
C, DUMMY, X, Y, BX, P, R, BP, K, D, BD = 0, 1, 2, 12, 44, 54, 64, 74, 84, 103, 105
SCALE = 1024
NORM = 128
EXTRA = 112
NEW_TOKENS = 42
from columns import Format


@torch.no_grad()
def compile_model(net, path="skill.dec", permutation=None):
    """Expand a standard checkpoint. No examples, loss, tuning, monkey-patching or hooks."""
    skill = Circuit(path)
    ops = list(skill.table)
    assert len(ops) == 3
    cfg = copy.deepcopy(net.m.config)
    if cfg.model_type not in ("llama", "qwen2"):
        raise ValueError("Expected Llama or Qwen2")
    d, v, i = net.dim, net.nv, cfg.intermediate_size
    dh = getattr(cfg, "head_dim", d // cfg.num_attention_heads)
    assert dh >= 32 and cfg.num_attention_heads % cfg.num_key_value_heads == 0
    q0 = cfg.num_attention_heads * dh
    k0 = cfg.num_key_value_heads * dh
    cfg.num_attention_heads += cfg.num_attention_heads // cfg.num_key_value_heads
    cfg.num_key_value_heads += 1
    cfg.head_dim = dh
    cfg.hidden_size = h = d + EXTRA
    cfg.vocab_size = v + NEW_TOKENS
    cfg.intermediate_size = i + 304
    cfg.rms_norm_eps *= d / h
    cfg._attn_implementation = "sdpa"
    meta = dict(old_vocab=v, digits=list(net.digits), ops=ops, repeat=skill.repeat)
    cfg.column_format = meta
    with no_init_weights():
        out = AutoModelForCausalLM.from_config(
            cfg, torch_dtype=net.lm.weight.dtype, attn_implementation="sdpa"
        )
    out.tie_weights()
    out.eval().requires_grad_(False)
    orig = dict(net.m.named_parameters())
    # RMSNorm compensation. Preserve the old computation on text up to numeric rounding.
    for name, p in out.named_parameters():
        src = orig[name]
        p.zero_()
        if "norm.weight" in name:
            p[:d].copy_(src.float() * math.sqrt(d / h))
            if name != "model.norm.weight":
                p[d:] = NORM / math.sqrt(h)
        else:
            p[tuple(slice(0, m) for m in src.shape)].copy_(src)
    emb = out.get_input_embeddings().weight[v:, d:]
    emb[:, C] = SCALE
    emb[:, DUMMY] = SCALE * NORM
    for j in range(10):
        emb[j, X + j] = SCALE
    for j in range(32):
        emb[j + 10, Y + j] = SCALE
    blocks = out.model.layers[-4:]
    omega = out.model.rotary_emb.inv_freq.detach().float().tolist()
    assert len(omega) == dh // 2

    def att(b):
        a = blocks[b].self_attn
        return (
            a.q_proj.weight[q0 : q0 + dh, d:],
            a.k_proj.weight[k0 : k0 + dh, d:],
            a.v_proj.weight[k0 : k0 + dh, d:],
            a.o_proj.weight[d:, q0 : q0 + dh],
        )

    def ff(b):
        a = blocks[b].mlp
        return a.gate_proj.weight[i:, d:], a.up_proj.weight[i:, d:], a.down_proj.weight[:, i:]

    def past(b, offset, src, dst, count):
        # RoPE dot product peaks at precisely the requested relative offset.
        aq, ak, av, ao = att(b)
        for j, w in enumerate(omega):
            if w < 0.04:
                continue
            aq[j, C] = 24 * math.cos(w * offset)
            aq[j + dh // 2, C] = -24 * math.sin(w * offset)
            ak[j, C] = 24
        for j in range(count):
            av[j, src + j] = 1
            ao[dst + j, j] = SCALE

    # Block 1. Read the other digit, and factor each learnt coefficient into two categorical vectors.
    # u = carry + 1 in [0,9]. Its successor is floor((F+9+u)/10).
    past(0, 1, X, BX, 10)
    gate, up, down = ff(0)

    def pair(j, left, right):
        gate[j, left] = 8
        up[j, right] = 1

    for t, op in enumerate(ops):
        for a in range(10):
            for b in range(10):
                j = (t * 10 + a) * 10 + b
                pair(j, BX + a, Y + t * 10 + b)
                val = skill.table[op][
                    a * 10 + b if permutation is None else permutation[a * 10 + b]
                ]
                q, r = divmod(val + 9, 10)
                if q < 0 or q > 9:
                    raise ValueError("coefficient outside carry domain")
                down[d + P + q, j] = SCALE / 8
                down[d + R + r, j] = SCALE / 8
    for j in (300, 301):
        pair(j, C, Y + 30 + j - 300)
    down[d + P + 1, 300] = SCALE / 8
    down[d + R + 9, 301] = SCALE / 8
    # Block 2. k = r_i + p_{i-1}. The extra carry bit propagates only at k=9.
    past(1, 2, P, BP, 10)
    gate, up, down = ff(1)
    for r in range(10):
        for p in range(10):
            j = 10 * r + p
            pair(j, R + r, BP + p)
            down[d + K + r + p, j] = SCALE / 8
    # Block 3. Causal attention selects the most recent non-propagating column.
    aq, ak, av, ao = att(2)
    j = min(range(len(omega)), key=lambda t: abs(omega[t] - 0.003))
    aq[j + dh // 2, C] = 128
    ak[j, C] = math.sqrt(dh) * 3 / (128 * omega[j])
    # Suppress the spacer and propagating tokens.
    j = dh // 2 - 1
    aq[j, C] = 128
    ak[j, X : X + 10] = -128
    ak[j, K + 9] = -128
    av[0, Y + 30] = 1
    for z in range(19):
        if z != 9:
            av[int(z >= 10), K + z] = 1
    ao[D, 0] = SCALE
    ao[D + 1, 1] = SCALE
    # Block 4. Align the bit with the next column, then emit the corresponding digit
    # through the original, untouched vocabulary rows of the receiving LM.
    past(3, 2, D, BD, 2)
    gate, up, down = ff(3)
    w = net.lm.weight[net.digits].float()
    # Invert the final normalizer gain so a high-gain channel cannot drown out the others.
    g = net.m.model.norm.weight.float()
    dual = torch.linalg.solve(w @ w.T, w)
    u = torch.nn.functional.normalize(dual * g / (g.square() + 1e-7), dim=1)
    idx = torch.tensor(net.digits)
    winners = net.lm((u * g * 64).to(net.lm.weight.dtype)).argmax(1)
    if not torch.equal(winners, idx):
        raise ValueError(("Digit readout unavailable", winners.tolist(), idx.tolist()))
    for z in range(19):
        for bit in (0, 1):
            j = 2 * z + bit
            pair(j, K + z, BD + bit)
            down[:d, j] = u[(z + bit) % 10] * (SCALE * 512 / 8)
    return out, Format(meta)


@torch.no_grad()
def predict(m, fmt, qs, full=False):
    x = torch.tensor([fmt.encode(q) for q in qs], device=m.device)
    slots = torch.tensor(fmt.slots(x.size(1)), device=m.device)
    if full:
        y = m(input_ids=x, use_cache=False).logits[:, slots]
    else:
        y = m(input_ids=x, use_cache=False, logits_to_keep=slots).logits
    ids = y.argmax(-1).cpu().tolist()
    return [fmt.decode(row) for row in ids]
