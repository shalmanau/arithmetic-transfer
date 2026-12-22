"""Out-of-pool replication. No test cases or reference numbers enter fitting."""
import random, json
from mine import inputs,export,learn
from fair_rules import fit
from fair_data import trains,valid,canon,OPS,out,save,value
from circuit import Circuit
import numpy as np
def check(buf):
    c=Circuit(buf)
    if list(c.repeat.values())!=[0,0,1]:return (0,0)
    wrong=[(o,a,b) for o in OPS for a in range(10) for b in range(10)
           if c.table[o][10*a+b]!=int(value((str(a),o,str(b))))]
    return int(all(o=='*' and b<2 for o,a,b in wrong)),int(not wrong)
used={canon(q) for group in [*trains,valid] for q in group}
pool={}
for q,y in inputs().items():
    if canon(q) not in used:
        pool[q]=y
        used.add(canon(q))
names=['original','smooth_tie','fixed_irls','poly_irls']
both=[]
for n in [3,4]:
    groups=[[q for q in pool if q[1]==o and len(q[0])==n] for o in OPS]
    results=[]
    for seed in range(100):
        rng=random.Random(920500+n*100+seed)
        rows={q:pool[q] for g in groups for q in rng.sample(g,64)}
        results.append([check(fit(rows,m)[0]) for m in names])
    scores=np.array(results)
    a,b=scores[:,:2,1].T
    s=dict(digits=n,methods=names,pool=list(map(len,groups)),
           domain=scores[:,:,0].sum(0).tolist(),all_cells=scores[:,:,1].sum(0).tolist(),
           gained=int(((a==0)&(b==1)).sum()),lost=int(((a==1)&(b==0)).sum()))
    print('REPLICATION',json.dumps(s))
    both.append(dict(summary=s,rows=results))
save('replication',both)
