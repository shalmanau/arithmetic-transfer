"""Repeat paired timing in randomized order and check packet identity with the original trials."""
import json, random, time, hashlib
from fair_rules import out, trains, fit, save
ordered=['original','search_grad','fixed_irls','fixed_grad','poly_irls','poly_grad','smooth_tie','ols']
base={}
for m in ordered:
    for r in json.loads((out/('rules_'+m+'.json')).read_text()):
        if r['source']=='teacher' and r['n']==384:
            base[m,r['split']]=r['hash']
rec=[]
rng=random.Random(384009)
for rep in range(3):
    runs=list(base)
    rng.shuffle(runs)
    for m,i in runs:
        t=time.perf_counter()
        buf,_=fit(trains[i],m)
        duration=time.perf_counter()-t
        assert hashlib.sha256(buf).hexdigest()==base[m,i]
        rec.append([rep,m,i,duration])
    save("timing",rec)
    print(rep,sum(x[-1] for x in rec))
