"""Paired CPU run. FP32 for every arm. One process per method, identical rows and evaluation."""
import json
import random
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter as clock

OUT=Path("bench_results")
OUT.mkdir(exist_ok=True)
if len(sys.argv)==1:
    from download import get
    get("r1")
    for mode in ["install","distill","labels"]:
        subprocess.run([sys.executable,"-u",__file__,mode],check=True)
    sys.exit()

import numpy as np
from mine import inputs, learn, export
from judge import value
from problems import OPS, questions
from base import Net
from native import compile_model
from columns import Format
import torch
from torch import nn
import torch.nn.functional as F

mode=sys.argv[1]
def rss():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2)

pool=inputs()
rng=random.Random(20261222)
train=[q for op in OPS for q in rng.sample([q for q in pool if q[1]==op and len(q[0])==3],512)]
data={q:pool[q] for q in train}
test={str(k if k!='paired' else 5):[tuple(x[0]) for x in d['examples']]
      for k,d in json.loads(Path('numbers/blank.json').read_text())['runs'].items()}
test["3"]=[q for i,o in enumerate(OPS) for q in [x for x in questions(o,3,200,12751+i) if x not in pool][:64]]
probe=random.Random(790)
xs=[str(probe.randrange(100,1000)) for _ in range(24)]
for b in ["0","1"]:
    test["3x"+b]=[(x,"*",b) for x in xs]
assert len(test["3"])==192 and not any(q in pool for qs in test.values() for q in qs)
torch.set_num_threads(4)
torch.manual_seed(47)
net=Net("r1")
net.m.float()
assert net.lm.weight.dtype==torch.float32
assert len(net.digits)==10 and len(set(net.digits))==10
meta=dict(old_vocab=net.nv,digits=list(net.digits),ops=list(OPS),repeat={o:int(o=="*") for o in OPS})
fmt=Format(meta)
def encode(qs):
    return torch.tensor([fmt.encode(q) for q in qs])
def labels(qs,teacher=False):
    return torch.tensor([[int(x) for x in (data[q] if teacher else value(q)).zfill(len(q[0])+1)[::-1]] for q in qs])

out=dict(mode=mode,seed=47,initial_peak=rss(),device="cpu",dtype="float32",scores={},answers={})
start=clock()
if mode=="install":
    stats,pairs=learn(data)
    buf=export(pairs)
    out.update(same=buf==Path("skill.dec").read_bytes(),extract_s=clock()-start,stats=stats)
    assert dict(zip(OPS,[p[0] for p in pairs]))==meta["repeat"]
    model,fmt=compile_model(net,buf)
    out.update(parameters=sum(p.numel() for p in model.parameters()))
    def predict(x):
        return model(x,use_cache=False,logits_to_keep=torch.arange(3,x.size(1),2)).logits.argmax(-1)
else:
    # Fit the low-rank delta to the LAST down projection. No other base weights change.
    # Cache its input and the original residual after this block. This is equivalent
    # to rerunning the whole frozen model on each minibatch. Verify explicitly below.
    body=net.m.model
    W=body.embed_tokens.weight
    symbols=[net.ids(op)[0] for op in OPS]
    emb=torch.cat([W[net.digits]]+[(W[net.digits]+W[op])/2**.5 for op in symbols]+[W[[net.ids('=')[0],net.ids('.')[0]]]])
    norm=body.norm
    body.norm=nn.Identity()
    down=body.layers[-1].mlp.down_proj
    cache=[]
    def capture(m,inp,y):
        cache.append(inp[0][:,3::2].contiguous())
    def frozen(x):
        handle=down.register_forward_hook(capture)
        try:
            h=body(inputs_embeds=F.embedding(x-net.nv,emb),use_cache=False).last_hidden_state
        finally:
            handle.remove()
        return cache.pop(),h[:,3::2].contiguous()
    tokens=encode(train)
    def get_train():
        parts=[frozen(x) for x in tokens.split(64)]
        return [torch.cat(a,0) for a in zip(*parts)]
    X,H=get_train()
    out["cache_s"]=clock()-start
    # Static diagonal rescaling learned on training data only, absorbed into A/B.
    scale=X.square().mean((0,1)).sqrt().clamp_min(1e-5)
    gain=H.square().mean().sqrt()
    rank=32
    A=nn.Linear(down.in_features,rank,bias=False)
    B=nn.Linear(rank,net.dim,bias=False)
    nn.init.zeros_(B.weight)
    head=nn.Linear(net.dim,10)
    # The frozen model's final RMSNorm scale can be absorbed in the new head.
    def readout(h):
        return head(F.rms_norm(h,(net.dim,),eps=norm.variance_epsilon))
    def delta(x):
        return gain*B(A(x/scale))
    def logits(x,h):
        return readout(h+delta(x))
    params=list(nn.ModuleList([A,B,head]).parameters())
    opt=torch.optim.AdamW(params,lr=0.003)
    epochs=100
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=0.0001)
    y=labels(train,mode=="distill")
    out.update(trainable=sum(p.numel() for p in params),rank=rank,epochs=epochs,progress=[])
    with torch.enable_grad():
        for ep in range(1,epochs+1):
            for ix in torch.randperm(len(train)).split(128):
                opt.zero_grad(set_to_none=True)
                z=logits(X[ix],H[ix])
                loss=F.cross_entropy(z.flatten(0,1),y[ix].flatten())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.)
                opt.step()
            scheduler.step()
            if ep in [1,4,10,20,50,100]:
                with torch.no_grad():
                    pred=torch.cat([logits(x,h).argmax(-1) for x,h in zip(X.split(128),H.split(128))])
                    hits=pred.eq(y)
                    rec=[ep,int(hits.all(1).sum()),float(hits.float().mean()),clock()-start]
                    out["progress"].append(rec)
                    print("TRAIN",mode,rec,flush=True)
    def add_delta(m,inp,y):
        return y+delta(inp[0])
    def direct(x):
        handle=down.register_forward_hook(add_delta)
        try:
            h=body(inputs_embeds=F.embedding(x-net.nv,emb),use_cache=False).last_hidden_state
            return readout(h[:,3::2])
        finally:
            handle.remove()
    def predict(x):
        return torch.tensor(net.digits)[direct(x).argmax(-1)]
out.update(fit_s=clock()-start,fit_peak=rss())
if mode!="install":
    with torch.no_grad():
        control=direct(tokens[:32])
        approx=logits(X[:32],H[:32])
        out["cache_diff"]=float((control-approx).abs().max())
        assert torch.equal(control.argmax(-1),approx.argmax(-1))
    del X,H
print("FIT",mode,json.dumps(out),flush=True)
for k in ["3","5","8","32","100","3x0","3x1"]:
    qs=test[k]
    t=clock()
    ids=torch.cat([predict(x) for x in encode(qs).split(max(1,256//(len(qs[0][0])+1)))])
    elapsed=clock()-t
    hits=ids.eq(torch.tensor(net.digits)[labels(qs)])
    out["scores"][k]=[int(hits.all(1).sum()),len(qs),round(float(hits.float().mean()),5),round(elapsed,4)]
    out["answers"][k]=[list(q)+[p] for q,p in zip(qs,ids.tolist())]
out.update(peak=rss())
(OUT/(mode+".json")).write_text(json.dumps(out))
print("RESULT",mode,json.dumps({k:v for k,v in out.items() if k!="answers"}))
