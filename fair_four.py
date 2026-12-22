"""Replication of the fastest all-correct grid points on a different input length.
One four-digit training set. Nine timing repetitions do not give nine data sets."""
import fair_budget as budget
from fair_rules import fit,run,main,out,save,Circuit,value
from fair_data import OPS,canon
import random,time,hashlib,mine,json
all_rows={}
seen=set()
for q,y in mine.inputs().items():
    if len(q[0])==4 and canon(q) not in seen:
        seen.add(canon(q))
        all_rows[q]=y
rng=random.Random(631028)
data={q:all_rows[q] for o in OPS for q in rng.sample([k for k in all_rows if k[1]==o],384)}
config={'original':1,'search_grad':64,'fixed_irls':1,'fixed_grad':64,'poly_irls':1,'poly_grad':8}
mine.robust=budget.fr.robust=budget.irls
budget.fr.minimize=budget.capped
r={}
for rep in range(9):
    order=list(config)
    rng.shuffle(order)
    for name in order:
        budget.cap=config[name]
        budget.steps=0
        start=time.perf_counter()
        buf,_=fit(data,name)
        elapsed=time.perf_counter()-start
        h=hashlib.sha256(buf).hexdigest()
        c=Circuit(buf)
        if name not in r:
            wrong=[(o,a,b) for o in OPS for a in range(10) for b in range(10)
                if c.table[o][10*a+b]!=int(value((str(a),o,str(b))))]
            r[name]=dict(hash=h,cap=config[name],seconds=[],cells=300-len(wrong),
                domain=280-sum(o!='*' or b>=2 for o,a,b in wrong),repeat=list(c.repeat.values()),
                correct=sum(run(c,q)==value(q) for q in main))
        assert h==r[name]['hash']
        r[name]['seconds'].append(elapsed)
for name,record in r.items():print(name,record)
save('four',dict(teacher_correct=sum(int(y)==int(value(q)) for q,y in data.items()),results=r))
