"""Control: same decimal alignment, same 300 cells, same noisy answers.
Compare robust regression with a torch student trained by gradients.
This measures learning the coefficients only; no LM forward pass here.
"""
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
    for mode in ["original","fixed","gradient","rank2","poly"]:
        subprocess.run([sys.executable,"-u",__file__,mode],check=True)
    sys.exit()

import numpy as np
import torch
from mine import inputs, learn, features, robust, export
from judge import value
from problems import OPS, questions
from circuit import Circuit
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
mode=sys.argv[1]
pool=inputs()
test={int(k if k!='paired' else 5):[tuple(x[0]) for x in d['examples']]
      for k,d in json.loads(Path('numbers/blank.json').read_text())['runs'].items()}
seen=set(pool)
test[3]=[q for i,o in enumerate(OPS) for q in [x for x in questions(o,3,200,12751+i) if x not in seen][:64]]
assert len(test[3])==192 and not any(q in seen for qs in test.values() for q in qs)

long=[q for k in sorted(test) if k>3 for q in test[k]]

def gradient(X,y):
    # Each row of each design matrix aggregates pairs of digits across places.
    # No single-column or carry labels, just teacher numbers.
    if mode=="rank2":
        u=torch.nn.Parameter(torch.randn(3,10,2))
        v=torch.nn.Parameter(torch.randn(3,2,10))
        params=[u,v]
        def table():
            return u@v
    else:
        z=torch.nn.Parameter(torch.zeros(3,10,10))
        params=[z]
        def table():
            return z
    for eps in (0.5,0.05,0.005,0.0005):
        opt=torch.optim.LBFGS(params,max_iter=150,line_search_fn="strong_wolfe",
                              tolerance_grad=1e-8,tolerance_change=1e-11)
        def closure():
            opt.zero_grad()
            t=table()
            pred=torch.bmm(X,t.reshape(3,100,1)).squeeze(2)
            residuals=torch.cat([(pred-y).flatten(),t.diff(n=2,dim=1).flatten(),t.diff(n=2,dim=2).flatten()])
            loss=torch.sqrt(residuals.square()+eps**2).sum()
            loss.backward()
            return loss
        opt.step(closure)
    return table().detach().numpy().reshape(3,100)

def fit(rows):
    if mode=="original":
        return learn(rows)[1]
    blocks=[{q:y for q,y in rows.items() if q[1]==op} for op in OPS]
    # Use the same input formatting policy as the direct LoRA comparison.
    reps=[int(all(len(q[2])==1 for q in block)) for block in blocks]
    xyw=[features(block,r) for block,r in zip(blocks,reps)]
    if mode=="fixed":
        coefs=[robust(x,y,w,1) for x,y,w in xyw]
    elif mode=="poly":
        a,b=np.indices((10,10)).reshape(2,100)
        Z=np.stack([np.ones(100),a,b,a*b],axis=1)
        coefs=[Z@robust(x@Z,y,w) for x,y,w in xyw]
    else:
        X=torch.from_numpy(np.stack([x*w[:,None] for x,y,w in xyw]))
        Y=torch.from_numpy(np.stack([y*w for x,y,w in xyw]))
        coefs=gradient(X,Y)
    return [(r,np.clip(np.rint(v),-120,120).astype("i1")) for r,v in zip(reps,coefs)]

def score(c,q):
    try:
        return int(c.run(*q)==value(q))
    except ValueError:
        return 0
results=[]
def rss():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2)
for seed in range(20261222,20261227):
    rng=random.Random(seed)
    torch.manual_seed(seed)
    samples=[rng.sample([q for q in pool if q[1]==op and len(q[0])==3],512) for op in OPS]
    for n in [512,64]:
        rows={q:pool[q] for block in samples for q in block[:n]}
        start=clock()
        packet=export(fit(rows))
        elapsed=clock()-start
        c=Circuit(packet)
        wrong=[(o,a,b) for o in OPS for a in range(10) for b in range(10)
               if c.table[o][10*a+b]!=int(value((str(a),o,str(b))))]
        r=dict(seed=seed,n=n,mode=mode,seconds=round(elapsed,6),peak=rss(),
               short=sum(score(c,q) for q in test[3]),long=sum(score(c,q) for q in long),
               all_cells=300-len(wrong),domain=280-sum(o!='*' or b>=2 for o,a,b in wrong),
               same=packet==Path("skill.dec").read_bytes(),
               repeat=list(c.repeat.values()),ones=list(c.table["*"][1::10]))
        print("PRIOR",json.dumps(r))
        results.append(r)
(OUT/(mode+".json")).write_text(json.dumps(results))
