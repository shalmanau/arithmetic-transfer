"""Supplementary accuracy-only probes after the first three splits. No model selection."""
from fair_rules import fit, run
from fair_data import *
from circuit import Circuit
def exact(packet):
    c=Circuit(packet)
    if list(c.repeat.values())!=[0,0,1]:return (0,0)
    wrong=[(o,a,b) for o in OPS for a in range(10) for b in range(10)
           if c.table[o][10*a+b]!=int(value((str(a),o,str(b))))]
    return int(all(o=='*' and b<2 for o,a,b in wrong)),int(not wrong)

pool={q:y for split in trains for q,y in split.items()}
assert len(pool)==3456
names=['original','smooth_tie','fixed_irls','fixed_grad','poly_irls','poly_grad']
resamples=[]
for seed in range(100):
    rng=random.Random(920090+seed)
    data={q:pool[q] for o in OPS for q in rng.sample([k for k in pool if k[1]==o],64)}
    resamples.append([exact(fit(data,m)[0]) for m in names])
summary=dict(methods=names,domain=np.sum(np.array(resamples)[:,:,0],axis=0).tolist(),
             all_cells=np.sum(np.array(resamples)[:,:,1],axis=0).tolist())
a,b=np.array(resamples)[:,:2,1].T
summary.update(tie_gain=int(((a==0)&(b==1)).sum()),tie_loss=int(((a==1)&(b==0)).sum()))
print("RESAMPLED",json.dumps(summary))
sweeps=[]
for split,raw in enumerate(trains):
    rng=random.Random(6400+split)
    labels=variants(raw,'clean')
    order={o:rng.sample([q for q in labels if q[1]==o],384) for o in OPS}
    offsets={q:rng.randrange(1,10000) for q in labels}
    for fault in ['uniform','plus111']:
        for percent in range(0,101,10):
            data=labels.copy()
            for o in OPS:
                for q in order[o][:round(384*percent/100)]:
                    data[q]=str((int(labels[q])+(offsets[q] if fault=='uniform' else 111))%10000)
            numbers=[]
            for m in names:
                c=Circuit(fit(data,m)[0])
                numbers.append(sum(run(c,q)==value(q) for q in main))
            r=[split,fault,percent,numbers]
            sweeps.append(r)
            print("FAULT",json.dumps(r))
save("stress",dict(summary=summary,resamples=resamples,sweeps=sweeps))
