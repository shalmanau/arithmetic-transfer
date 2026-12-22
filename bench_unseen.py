"""Pair the two algorithms on exactly the same 192 donor traces. No hyperparameter search."""
import os, json, random, gc
from pathlib import Path
from time import perf_counter
os.environ['HF_HUB_DISABLE_XET']='1'
from download import get
get('r1')
from bench_table import fit, pool, OPS, export, Circuit, value, test
from base import Net
from native import compile_model
import torch

rng=random.Random(0)
rows={q:pool[q] for o in OPS for q in rng.sample([q for q in pool if q[1]==o and len(q[0])==3],64)}
assert all(q[2] not in ('0','1') for q in pool if q[1]=='*')
net=Net('r1')
results={}
cases={str(n):qs for n,qs in test.items()}
rng=random.Random(790)
for n in [3,100]:
    xs=[str(rng.randrange(10**(n-1),10**n)) for _ in range(24)]
    for b in ['0','1','7']:
        cases[str(n)+'x'+b]=[(x,'*',b) for x in xs if (x,'*',b) not in pool]
for method in ['original','poly_robust']:
    start=perf_counter()
    packet=export(fit(rows,method))
    elapsed=perf_counter()-start
    path=Path('bench_results')/(method+'.dec')
    path.write_bytes(packet)
    c=Circuit(packet)
    start=perf_counter()
    model,fmt=compile_model(net,path)
    res=dict(fit=elapsed,install=perf_counter()-start,one=c.table['*'][1::10],scores={})
    for key,qs in cases.items():
        x=torch.tensor([fmt.encode(q) for q in qs])
        correct=offset=0
        for batch in x.split(max(1,256//(len(qs[0][0])+1))):
            logits=model(batch,use_cache=False,logits_to_keep=torch.arange(3,x.size(1),2)).logits
            ids=logits.argmax(-1).tolist()
            del logits
            for pred in ids:
                q=qs[offset]
                correct+=int(pred==[net.digits[int(d)] for d in value(q).zfill(len(q[0])+1)[::-1]])
                offset+=1
        res['scores'][key]=[correct,len(qs)]
    del model
    gc.collect()
    print('UNSEEN',method,json.dumps(res))
    results[method]=res
Path('bench_results/unseen.json').write_text(json.dumps(results))
