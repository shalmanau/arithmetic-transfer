"""Exploratory solver-budget sweep. Same loss, nine epsilons, data, candidate grid and scoring."""
import hashlib, time, random
import numpy as np
from scipy.optimize import minimize
import fair_rules as fr
import mine
from fair_data import trains,main,value,out,save
from circuit import Circuit
import json

def irls(x,y,w,smooth=0):
    global steps
    A=x*w[:,None]
    b=y*w
    if smooth:
        eye=np.eye(100).reshape(10,10,100)
        D=np.vstack([np.diff(eye,n=2,axis=i).reshape(-1,100) for i in [0,1]])
        A=np.vstack([A,smooth*D])
        b=np.r_[b,np.zeros(len(D))]
    v=np.zeros(A.shape[1])
    for eps in [.5,.2,.1,.05,.02,.005,.001,.0001,.00001]:
        for _ in range(cap):
            weights=1/np.hypot(eps,A@v-b)
            lhs=(A.T*weights)@A+np.eye(A.shape[1])*1.e-9
            v=np.linalg.solve(lhs,A.T@(b*weights))
            steps+=1
    return np.clip(np.rint(v),-120,120).astype("i1")

def capped(*args,**kwargs):
    global steps
    kwargs['options']['maxiter']=cap
    res=minimize(*args,**kwargs)
    steps+=res.nit
    return res

if __name__=="__main__":
    # Inject the iteration caps in this separate process only.
    mine.robust=fr.robust=irls
    fr.minimize=capped
    configs=[(m,k,i) for m in ['original','search_grad','fixed_irls','fixed_grad','poly_irls','poly_grad']
        for k in ([1,2,4,8] if not m.endswith('grad') else [1,2,4,8,16,32,64,150]) for i in range(3)]
    random.Random(7585).shuffle(configs)
    rec=[]
    for method,cap,i in configs:
        steps=0
        start=time.perf_counter()
        buf,_=fr.fit(trains[i],method)
        elapsed=time.perf_counter()-start
        h=hashlib.sha256(buf).hexdigest()
        if cap==(150 if method.endswith('grad') else 8):
            full=next(r for r in json.loads((out/('rules_'+method+'.json')).read_text())
                if r['split']==i and r['source']=='teacher' and r['n']==384)
            assert full['hash']==h
        c=Circuit(buf)
        correct=sum(fr.run(c,q)==value(q) for q in main)
        rec.append(dict(method=method,split=i,cap=cap,iterations=steps,seconds=round(elapsed,7),correct=correct,hash=h))
        if len(rec)%12==0:
            print(len(rec),sum(r['seconds'] for r in rec))
            save('budget',rec)
    save('budget',rec)
