"""Control for the arithmetic prior and quality of donor traces."""
import json, random
from pathlib import Path
from time import perf_counter
import numpy as np
from mine import inputs, learn, export, robust, features
from judge import value
from circuit import Circuit
from problems import OPS, questions

pool=inputs()
test={int(k if k!='paired' else 5):[tuple(x[0]) for x in d['examples']]
      for k,d in json.loads(Path('numbers/blank.json').read_text())['runs'].items()}
seen=set(pool)
test[3]=[q for i,o in enumerate(OPS) for q in [x for x in questions(o,3,200,12751+i) if x not in seen][:64]]
assert len(test[3])==192 and not any(q in seen for qs in test.values() for q in qs)

long=[q for k in sorted(test) if k>3 for q in test[k]]
grid=np.indices((10,10)).reshape(2,100).T
Z=np.column_stack([np.ones(100),grid,grid[:,0]*grid[:,1]])

def fit(rows,method):
    if method=='original':
        return learn(rows)[1]
    pairs=[]
    for op in OPS:
        block={q:y for q,y in rows.items() if q[1]==op}
        candidates=[]
        for mode in ([0,1] if any(len(q[2])==1 for q in block) else [0]):
            X,y,w=features(block,mode)
            A=X@Z if 'poly' in method else X
            if 'robust' in method:
                coef=robust(A,y,w)
            else:
                coef=np.linalg.lstsq(A*w[:,None],y*w,rcond=None)[0]
            vals=Z@coef if 'poly' in method else coef
            table=np.clip(np.rint(vals),-120,120).astype('i1')
            candidates.append((int((X@table==y).sum()),mode,table))
        pairs.append(max(candidates,key=lambda t:t[0])[1:])
    return pairs

def score(c,q):
    try:
        return int(c.run(*q)==value(q))
    except ValueError:
        return 0

results=[]
for seed in range(20261222,20261227):
    rng=random.Random(seed)
    samples=[rng.sample([q for q in pool if q[1]==op and len(q[0])==3],512) for op in OPS]
    for n in [512,32,8]:
        rows={q:pool[q] for block in samples for q in block[:n]}
        for method in ['original','robust','ols','ols_clean','poly_ols','poly_robust']:
            data={q:value(q) for q in rows} if method.endswith('clean') else rows
            start=perf_counter()
            c=Circuit(export(fit(data,method)))
            elapsed=perf_counter()-start
            results.append([seed,n,method,sum(score(c,q) for q in test[3]),sum(score(c,q) for q in long),round(elapsed,5)])
print('columns: seed, rows per op, estimator, exact /',len(test[3]),'long /',len(long),'fit seconds')
for r in results:
    print('RESULT',json.dumps(r))
Path('bench_results').mkdir(exist_ok=True)
Path('bench_results/control.json').write_text(json.dumps(results))

# Independent resampling of the same pool. Check all table entries, not only the test cases.
reference=Path('skill.dec').read_bytes()
trials=[]
for seed in range(100):
    rng=random.Random(seed)
    samples=[rng.sample([q for q in pool if q[1]==op and len(q[0])==3],64) for op in OPS]
    for n in [8,16,32,64]:
        rows={q:pool[q] for block in samples for q in block[:n]}
        start=perf_counter()
        packet=export(fit(rows,'poly_robust'))
        elapsed=perf_counter()-start
        c=Circuit(packet)
        correct=all(c.repeat[o]==int(o=='*') and all(
            c.table[o][10*a+b]==int(value((str(a),o,str(b))))
            for a in range(10) for b in range(10)) for o in OPS)
        trials.append([seed,n,packet==reference,correct,elapsed])
for n in [8,16,32,64]:
    group=[r for r in trials if r[1]==n]
    print('RECOVERY',n,sum(r[2] for r in group),sum(r[3] for r in group),np.median([r[4] for r in group]))
Path('bench_results/recovery.json').write_text(json.dumps(trials))
