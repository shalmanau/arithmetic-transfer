from pathlib import Path
import os, json, time
import torch, numpy as np
from tokenizers import Tokenizer
from safetensors.torch import load_file
from time import perf_counter as clock
from transformers import AutoModelForCausalLM, AutoConfig, DynamicCache
from transformers.modeling_utils import no_init_weights

os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.set_num_threads(int(os.environ.get("THREADS", 8)))
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)


class Net:
    def __init__(self, key):
        t = clock()
        self.path = Path("models") / key
        self.key = key
        self.tok = Tokenizer.from_file(str(self.path / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.no_truncation()
        self.cfg = AutoConfig.from_pretrained(self.path, local_files_only=True)
        self.cfg._attn_implementation = "sdpa"
        with no_init_weights():
            self.m = AutoModelForCausalLM.from_config(
                self.cfg, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
            )
        w = load_file(self.path / "model.safetensors")
        r = self.m.load_state_dict(w, strict=False, assign=True)
        if self.cfg.tie_word_embeddings:
            self.m.tie_weights()
        assert not r.unexpected_keys and set(r.missing_keys) <= set(["lm_head.weight"]), r
        self.m.eval().requires_grad_(False)
        self.emb = self.m.get_input_embeddings()
        self.lm = self.m.get_output_embeddings()
        self.nv, self.dim = self.lm.weight.shape
        self.digits = self.ids("0123456789")
        print(
            "loaded",
            key,
            self.dim,
            self.nv,
            sum(p.numel() for p in self.m.parameters()),
            clock() - t,
            self.lm.weight.dtype,
            flush=True,
        )

    def ids(self, s):
        return self.tok.encode(s, add_special_tokens=False).ids

    def text(self, t):
        return self.tok.decode(list(t), skip_special_tokens=False)

    def encode(self, ss):
        return torch.tensor([self.ids(s) for s in ss], dtype=torch.long)

    def body(self, ids, cache=None, **kwargs):
        return self.m.model(
            input_ids=ids, past_key_values=cache, use_cache=cache is not None, **kwargs
        ).last_hidden_state

    def top(self, h, bs=160):
        out = []
        for a in h.split(bs):
            z = self.lm(a)
            out.append(z.argmax(-1))
        return torch.cat(out)

    def generate(self, prompts, n, restrict=False, with_scores=False):
        x = self.encode(prompts)
        kv = DynamicCache()
        pred = []
        logs = []
        for j in range(n):
            h = self.body(x, cache=kv)[:, -1].contiguous()
            if restrict:
                z = torch.nn.functional.linear(h, self.lm.weight[self.digits])
                idx = torch.tensor(self.digits)[z.argmax(-1)]
            else:
                z = self.lm(h)
                idx = z.argmax(-1)
            pred.append(idx)
            if with_scores:
                logs.append(z.float() if restrict else z[:, self.digits].float())
            x = idx[:, None]
        ans = [self.text(t) for t in torch.stack(pred, 1).tolist()]
        if with_scores:
            return ans, torch.stack(logs, 1).numpy()
        return ans


if __name__ == "__main__":
    import sys

    net = Net(sys.argv[1])
    for n in [8, 64, 256]:
        rng = np.random.default_rng(128)
        a, b = rng.integers(100, 999, (2, n))
        ss = [f"{i}+{j}=" for i, j in zip(a, b)]
        t = clock()
        p = net.generate(ss, 4)
        dt = clock() - t
        print(
            n,
            round(dt, 3),
            round(n * 11 / dt, 1),
            p[:5],
            sum(x.startswith(str(i + j)) for x, i, j in zip(p, a, b)),
            flush=True,
        )
