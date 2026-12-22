"""Task-blind discovery. The sole source of supervision is ask(batch) -> batch of response words."""
from itertools import product
import numpy as np
from packet import simulate

def discover(ask,alphabet=4,limit=8,max_depth=4):
    letters=list(product(range(alphabet),repeat=1))
    seen={}
    def query(words):
        missing=sorted(set(words)-set(seen))
        for n in sorted(set(map(len,missing))):
            batch=[w for w in missing if len(w)==n]
            if not batch:continue
            y=ask(np.array(batch,dtype=np.int64))
            if y.shape!=(len(batch),n):raise ValueError('Expected one answer per symbol')
            seen.update(zip(batch,[tuple(map(int,row)) for row in y]))
        return [seen[w] for w in words]
    def infer(d):
        # The response to a continuation includes every output along its path.
        probes=list(product(range(alphabet),repeat=d))
        def signatures(prefixes):
            rows=query([p+e for p in prefixes for e in probes])
            return [tuple(r[-d:] for r in rows[i:i+len(probes)]) for i in range(0,len(rows),len(probes))]
        reps=[()]
        ids={signatures(reps)[0]:0}
        table=[]
        while len(table)<len(reps):
            p=reps[len(table)]
            ext=[p+a for a in letters]
            reply=query(ext)
            ns=signatures(ext)
            row=[]
            for w,y,sig in zip(ext,reply,ns):
                if sig not in ids:
                    if len(reps)>=limit:return None
                    ids[sig]=len(reps)
                    reps.append(w)
                row.append([ids[sig],y[-1]])
            table.append(row)
        return table
    # Always the same behavioural validation, without knowing any target labels.
    r=np.random.default_rng(31250)
    probe=r.integers(alphabet,size=(160,16))
    for j in range(1,5):
        a=r.integers(alphabet,size=(24,j))
        probe=np.vstack([probe,np.tile(a,(1,16))[:,:16]])
    y=ask(probe)
    results=[]
    best=None
    for d in range(1,max_depth+1):
        cand=infer(d)
        if cand is None:
            results.append([d,None,None,None])
            continue
        hits=simulate(cand,probe)==y
        exact=int(hits.all(1).sum())
        results.append([d,len(cand),exact,int(hits.sum())])
        score=(exact,int(hits.sum()),-len(cand))
        if best is None or score>best[0]:best=score,cand,d
        if hits.all():break
    if best is None:raise ValueError("Exceeded the state limit at every depth")
    return best[1],dict(depth=best[2],states=len(best[1]),queries=len(seen),max_query=max(map(len,seen)),
                       validation=len(probe),consistent=best[0][0]==len(probe),scores=results)
