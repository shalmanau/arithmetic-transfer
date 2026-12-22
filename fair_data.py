"""Protocol fixed before fitting. Deterministic disjoint split of saved raw traces."""
import json, random, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from problems import OPS, questions
from judge import value

out=Path('fair_results')
out.mkdir(exist_ok=True)
def save(name,d):
    (out/(name+'.json')).write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')))

def canon(q):
    a,o,b=q
    return (min(a,b),o,max(a,b)) if o=='+' else q

def splits():
    blocks=[]
    used=set()
    for ix in range(4):
        rows={}
        cost=0.
        sub=[]
        for i,op in enumerate(OPS):
            eligible={}
            for j in range(2*ix,min(2*ix+2,7)):
                doc=json.loads(Path(f'traces/3_{i}_{j}.json').read_text())
                cost+=doc['seconds']
                for r in doc['examples']:
                    q=tuple(r['x'])
                    if canon(q) in used: continue
                    if 1<=len(r['y'])<=4 and r['y'].isascii() and r['y'].isdigit():
                        eligible[q]=str(int(r['y']))
                        used.add(canon(q))
            sub.append(len(eligible))
            rng=random.Random(920100+100*ix+i)
            chosen=rng.sample(list(eligible),96 if ix==3 else 384)
            rows.update({q:eligible[q] for q in chosen})
        blocks.append((rows,cost,sub))
    return blocks

blocks=splits()
trains=[x[0] for x in blocks[:3]]
valid=blocks[3][0]
used={canon(tuple(r['x'])) for path in Path('traces').glob('*.json')
      for r in json.loads(path.read_text())['examples']}
old=json.loads(Path('numbers/blank.json').read_text())['runs']
used.update(canon(tuple(q[0])) for d in old.values() for q in d['examples'])
for i,o in enumerate(OPS):
    used.update(canon(q) for q in questions(o,3,200,12751+i))
tests={}
for style,lengths,count in [('random',[3,5,8,32,100],32),('chain',[8,32,100],16)]:
    for n in lengths:
        qs=[]
        for i,o in enumerate(OPS):
            candidates=questions(o,n,60 if style=='chain' and o=='*' else 200,470000+1000*n+i+10*(style=='chain'),style)
            m=0
            for q in candidates:
                if canon(q) in used: continue
                qs.append(q)
                used.add(canon(q))
                m+=1
                if m==count: break
            assert m==count
        tests[style+str(n)]=qs
for n in [3,100]:
    rng=random.Random(491239+n)
    xs=rng.sample(range(100,1000),24) if n==3 else [rng.randrange(10**99,10**100) for _ in range(24)]
    for b in ['0','1']:
        tests['x'+b+'_'+str(n)]=[(str(x),'*',b) for x in xs]

main=[q for key,qs in tests.items() if not key.startswith('x') for q in qs]
combined=[q for t in [*trains,valid,*tests.values()] for q in t]
assert len(combined)==len(set(map(canon,combined))) and len(main)==624
def digest(xs):
    return hashlib.sha256(json.dumps(xs,sort_keys=True).encode()).hexdigest()
def variants(rows,source):
    if source=='clean': return {q:value(q) for q in rows}
    return rows
def take(rows,n):
    return {q:rows[q] for o in OPS for q in [k for k in rows if k[1]==o][:n]}
def describe():
    return dict(test_digest=digest(tests),test_sizes={k:len(q) for k,q in tests.items()},
        splits=[dict(n=len(rows),available=counts,correct=sum(value(q)==y for q,y in rows.items()),
        correct_by_op=[sum(value(q)==y for q,y in rows.items() if q[1]==op) for op in OPS],
        traces_s=t,digest=digest(list(rows.items()))) for rows,t,counts in blocks])
if __name__=='__main__':
    print(describe())
    save('design',describe())
