"""Compare estimators with shared priors and identical execution. Run with OPENBLAS_NUM_THREADS=1."""
import resource, sys, time, subprocess, hashlib
from fair_data import *
from mine import learn, robust, features, export, shuffled
from circuit import Circuit
from scipy.optimize import minimize
now=time.perf_counter
def rss():return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2)

def grad(x,y,w,s):
    A=x*w[:,None]
    b=y*w
    if s:
        eye=np.eye(100).reshape(10,10,100)
        D=np.vstack([np.diff(eye,n=2,axis=i).reshape(-1,100) for i in [0,1]])
        A=np.vstack([A,s*D])
        b=np.r_[b,np.zeros(len(D))]
    v=np.zeros(A.shape[1])
    # Analytic gradient of the smoothed absolute loss solved in mine.robust.
    # Same epsilon schedule, regularizer and start, capped at 150 iterations per stage.
    for eps in [.5,.2,.1,.05,.02,.005,.001,.0001,.00001]:
        def fg(z):
            err=A@z-b
            loss=np.hypot(err,eps)
            return loss.sum()+5e-10*(z@z), A.T@(err/loss)+1e-9*z
        res=minimize(fg,v,method="L-BFGS-B",jac=True,
                     options={"maxiter":150,"ftol":1e-11,"gtol":1e-8})
        if not np.isfinite(res.fun): raise ValueError("nonfinite objective")
        v=res.x
    return np.clip(np.rint(v),-120,120).astype("i1")

def fit(rows,method):
    if method in ("original","shuffle"):
        info,pairs=learn(shuffled(rows) if method=="shuffle" else rows)
        return export(pairs),[r["smooth"] for r in info]
    pairs=[]
    chosen=[]
    for op in OPS:
        block={q:y for q,y in rows.items() if q[1]==op}
        single=int(all(len(q[2])==1 for q in block))
        search=method in ("search_grad","smooth_tie")
        candidates=[]
        for m in (range(single+1) if search else [single]):
            X,y,w=features(block,m)
            A=X
            if method.startswith("poly"):
                a,b=np.indices((10,10)).reshape(2,100)
                Z=np.column_stack([np.ones(100),a,b,a*b])
                A=X@Z
            for s in ((0,.05,1.,10.) if search else [1. if method in ('fixed_grad','fixed_irls') else 0.]):
                if method.endswith('ols'):
                    v=np.linalg.lstsq(A*w[:,None],y*w,rcond=None)[0]
                elif method.endswith('grad'):
                    v=grad(A,y,w,s)
                else:
                    v=robust(A,y,w,s)
                if method.startswith("poly"):v=Z@v
                v=np.clip(np.rint(v),-120,120).astype('i1')
                agree=int((X@v==y).sum())
                candidates.append((agree,-m,s if method=="smooth_tie" else -s,v))
        _,neg,s,tab=max(candidates,key=lambda x:x[:3])
        chosen.append(abs(s))
        pairs.append((-neg,tab))
    return export(pairs),chosen

def run(c,q):
    try:return c.run(*q)
    except ValueError:return None

def measure(method):
    results=[]
    for i,base in enumerate(trains):
        for src in (['teacher'] if method=='shuffle' else ['teacher','clean']):
            for n in [8,32,64,384]:
                rows=variants(take(base,n),src)
                t=now()
                buf,s=fit(rows,method)
                elapsed=now()-t
                peak=rss()
                path=out/(hashlib.sha256(buf).hexdigest()+".dec")
                path.write_bytes(buf)
                c=Circuit(buf)
                t=now()
                answers={k:[run(c,q) for q in qs] for k,qs in tests.items()}
                infer=now()-t
                score={k:sum(a==value(q) for a,q in zip(answers[k],qs)) for k,qs in tests.items()}
                ops=[sum(a==value(q) for k,qs in tests.items() if not k.startswith('x')
                    for a,q in zip(answers[k],qs) if q[1]==op) for op in OPS]
                wrong=[(op,a,b) for op in OPS for a in range(10) for b in range(10)
                       if c.table[op][10*a+b]!=int(value((str(a),op,str(b))))]
                results.append(dict(method=method,split=i,source=src,n=n,fit=round(elapsed,7),eval=round(infer,7),
                    peak=peak,hash=path.stem,smooth=s,repeat=list(c.repeat.values()),score=score,op=ops,
                    correct=sum(ops),outside=sum(v for k,v in score.items() if k.startswith('x')),
                    train=sum(run(c,q)==y for q,y in rows.items()),
                    cells=300-len(wrong),domain=280-sum(o!='*' or b>=2 for o,a,b in wrong),
                    compilable=all(-9<=v<=90 for vec in c.table.values() for v in vec)))
    save("rules_"+method,results)
    print(method,round(sum(r['fit'] for r in results),3),[r["correct"] for r in results if r['n']==384])

methods=['ols','plain_irls','original','search_grad','fixed_irls','fixed_grad','poly_ols','poly_irls',
         'poly_grad','smooth_tie','shuffle']
if __name__=="__main__":
    if len(sys.argv)>1:
        measure(sys.argv[1])
    else:
        for m in methods:
            subprocess.run([sys.executable,'-u',__file__,m],check=True)
