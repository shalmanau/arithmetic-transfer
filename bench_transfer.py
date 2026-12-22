"""Run from the root of arithmetic-transfer. No credentials. Each method gets its own process."""
import os, sys, json, time, resource, random, subprocess, hashlib
from pathlib import Path
from time import perf_counter as now

OUT = Path("bench_results")
OUT.mkdir(exist_ok=True)
def write(tag, obj):
    (OUT / (tag+'.json')).write_text(json.dumps(obj, indent=1))
    print("RESULT",tag,json.dumps({k:v for k,v in obj.items() if k != 'answers'}),flush=True)

def main():
    def run(tag):
        subprocess.run([sys.executable,'-u',__file__,tag],check=True)
    for tag in ['extract','tiny-install','tiny-distill','tiny-labels']:
        run(tag)
    # Do not silently substitute a smaller model if this fetch fails.
    os.environ['HF_HUB_DISABLE_XET']='1'
    from download import get
    get('r1')
    for tag in ['r1-install','r1-labels','r1-distill']:
        run(tag)

if len(sys.argv)==1:
    main()
    sys.exit()

from mine import inputs, learn, export
from judge import value
from problems import OPS, questions
tag=sys.argv[1]
def rss():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2)
pool=inputs()
rng=random.Random(20261222)
# Same three-digit inputs, same order, no quality filter on teacher correctness.
train=[q for op in OPS for q in rng.sample([q for q in pool if q[1]==op and len(q[0])==3],512)]
data={q:pool[q] for q in train}
packet=OUT/'subset.dec'
if tag=='extract':
    t=now()
    stats,pairs=learn(data)
    packet.write_bytes(export(pairs))
    write(tag,dict(seconds=now()-t,peak_MiB=rss(),teacher_correct=sum(int(value(q))==int(y) for q,y in data.items()),
                   rows=len(data),stats=stats,same_as_full=packet.read_bytes()==Path('skill.dec').read_bytes()))
    sys.exit()

from base import Net
from tiny import blank
from native import compile_model
from columns import Format
from circuit import Circuit
import torch
from torch import nn
import torch.nn.functional as F
from transformers import LlamaConfig,LlamaForCausalLM
torch.manual_seed(47)
torch.set_num_threads(4)
test={int(k if k!='paired' else 5):[tuple(x[0]) for x in d['examples']]
      for k,d in json.loads(Path('numbers/blank.json').read_text())['runs'].items()}
seen=set(pool)
test[3]=[q for i,o in enumerate(OPS) for q in [x for x in questions(o,3,200,12751+i) if x not in seen][:64]]
assert len(test[3])==192 and not any(q in seen for qs in test.values() for q in qs)
tiny=tag.startswith('tiny')
install=tag.endswith('install')
net=blank() if tiny else Net('r1')
c=Circuit(packet)
fmt=Format(dict(old_vocab=net.nv,digits=list(net.digits),ops=list(c.table),repeat=c.repeat))
def encode(qs): return torch.tensor([fmt.encode(q) for q in qs])
def labels(qs,teacher=False):
    return torch.tensor([[int(x) for x in (data[q] if teacher else value(q)).zfill(len(q[0])+1)[::-1]] for q in qs])
def peak(): return rss()
out=dict(seed=47,training_rows=0 if install else len(train),initial_MiB=peak())
class LowRank(nn.Module):
    def __init__(self,layer,r=16):
        super().__init__()
        self.base=layer
        self.a=nn.Linear(layer.in_features,r,bias=False)
        self.b=nn.Linear(r,layer.out_features,bias=False)
        nn.init.zeros_(self.b.weight)
    def forward(self,x): return self.base(x)+self.b(self.a(x))

start=now()
if install:
    model,fmt=compile_model(net,packet)
    out.update(trainable=0,packet_bytes=packet.stat().st_size)
    def infer(x):
        return model(x,use_cache=False,logits_to_keep=torch.arange(3,x.size(1),2)).logits
elif tiny:
    # Same 761472 parameters and same token layout as the compiled four-block Llama.
    cfg=LlamaConfig(vocab_size=52,hidden_size=128,intermediate_size=320,num_hidden_layers=4,
        num_attention_heads=2,num_key_value_heads=2,head_dim=64,rope_theta=100000.,
        tie_word_embeddings=True,max_position_embeddings=8192,bos_token_id=None,eos_token_id=None)
    model=LlamaForCausalLM(cfg).float()
    def infer(x): return model(x,use_cache=False,logits_to_keep=torch.arange(3,x.size(1),2)).logits
    features=encode(train)
    epochs,lr=20,.003
else:
    # Cache the frozen prefix, charge its time to each independent run.
    # Position and operation are encoded in each input pair as in the compiler.
    model=net.m.model.float().requires_grad_(False)
    W=model.embed_tokens.weight
    symbols=[net.ids(op)[0] for op in OPS]
    emb=torch.cat([W[net.digits]]+[(W[net.digits]+W[op])/2**.5 for op in symbols]+[W[[net.ids('=')[0],net.ids('.')[0]]]])
    tail=nn.ModuleList(list(model.layers[-2:]))
    model.layers=nn.ModuleList(list(model.layers[:-2]))
    norm=model.norm
    model.norm=nn.Identity()
    def prefix(x):
        return model(inputs_embeds=F.embedding(x-net.nv,emb),use_cache=False).last_hidden_state
    features=torch.cat([prefix(x) for x in encode(train).split(64)])
    out['prefix_s']=round(now()-start,4)
    for layer in tail:
        for part,names in [(layer.self_attn,['q_proj','k_proj','v_proj','o_proj']),
                           (layer.mlp,['gate_proj','up_proj','down_proj'])]:
            for name in names:setattr(part,name,LowRank(getattr(part,name)))
    head=nn.Linear(net.dim,10)
    head.weight.data.copy_(W[net.digits]);head.bias.data.zero_()
    training=nn.ModuleList([tail,head])
    def tail_logits(h):
        pos=torch.arange(h.size(1)).unsqueeze(0)
        rot=model.rotary_emb(h,pos)
        for layer in tail:
            h=layer(h,position_ids=pos,position_embeddings=rot,use_cache=False)[0]
        return head(norm(h[:,3::2]))
    def infer(x): return tail_logits(prefix(x))
    epochs,lr=4,.001
if not install:
    torch.set_grad_enabled(True)
    parameters=[p for p in (model if tiny else training).parameters() if p.requires_grad]
    opt=torch.optim.AdamW(parameters,lr=lr)
    y=labels(train,tag.endswith('distill'))
    for ep in range(epochs):
        correct=0
        for ix in torch.randperm(len(train)).split(64):
            opt.zero_grad(set_to_none=True)
            z=infer(features[ix]) if tiny else tail_logits(features[ix])
            loss=F.cross_entropy(z.flatten(0,1),y[ix].flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,1.)
            opt.step()
            correct+=int((z.argmax(-1)==y[ix]).all(1).sum())
        if ep==0 or (ep+1)%4==0:print(tag,ep+1,correct,round(now()-start,2),flush=True)
    torch.set_grad_enabled(False)
    out.update(trainable=sum(p.numel() for p in parameters),epochs=epochs,lr=lr,online_final=correct)
    if not tiny: training.eval()
    model.eval()
out.update(fit_s=round(now()-start,4),fit_peak_MiB=peak(),scores={},answers={})
for length in [3,5,8,32,100]:
    qs=test[length]
    t=now()
    ids=torch.cat([infer(x).argmax(-1) for x in encode(qs).split(max(1,256//(length+1)))])
    elapsed=now()-t
    y=labels(qs)
    target=torch.tensor(net.digits)[y] if install else y
    hits=ids.eq(target)
    exact=hits.all(1)
    out['scores'][length]=[int(exact.sum()),len(qs),round(float(hits.float().mean()),4),round(elapsed,4)]
    out['answers'][length]=[list(q)+[p] for q,p in zip(qs,ids.tolist())]
    print(tag,length,out['scores'][length],flush=True)
out.update(peak_MiB=peak())
write(tag,out)
