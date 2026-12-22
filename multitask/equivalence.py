"""Independent, post hoc scoring only. No imports from this file in training, discovery or installation."""
from collections import deque
from pathlib import Path
import json
import numpy as np
from tasks import ALPH,KEYS,P,Y,TAGS,TRANS,EMIT,targets
from packet import unpack

# Reference semantics in human-readable alphabets. Deliberately separate from the learner.
def reference(name,state,c):
    if name=='fields':
        quoted,escaped=state
        if escaped:return (quoted,False),0
        if c=='\\':return (quoted,True),0
        if c=='"':return (not quoted,False),0
        return state,int(c==',' and not quoted)
    if name=='heading':
        d=0 if c=='N' else (state+{'L':-1,'R':1,'F':0}[c])%4
        return d,d
    if name=='switch':
        value,streak=state
        if c=='-':return (0,0),0
        if c=='.' or c==str(value):return (value,0),value
        if streak==2:return (1-value,0),1-value
        return (value,streak+1),value
    if name=='vending':
        if c=='R':return 0,3 if state else 0
        if c=='B':return (0,2) if state==3 else (state,1)
        return min(3,state+int(c)),0
    if name=='motif':
        s=state+c
        suffix=next(p for p in ('ABA','AB','A','') if s.endswith(p))
        return suffix,int(s=='ABAB')
    if name=='mystery':
        idx='abcd'.index(c)
        return int(TRANS[state,idx]),int(EMIT[state,idx])
    if name=='depth':
        if c=='(':state+=1
        if c==')' and state:state-=1
        return state,int(state==0)
    raise ValueError(name)

def check(k,tab):
    name=KEYS[k]
    initial={'switch':(0,0),'fields':(False,False),'motif':''}.get(name,0)
    queue=deque([(initial,0,'')])
    seen={(initial,0)}
    pairs=[]
    edges=0
    while queue:
        s,q,w=queue.popleft()
        pairs.append(dict(reference=s,extracted=q,witness=w))
        if len(pairs)>500:raise RuntimeError('No verdict, product graph too large')
        for x,c in enumerate(ALPH[k]):
            r,correct=reference(name,s,c)
            # Cross-check an actual representative against the original grading code.
            raw=np.asarray([[ALPH[k].index(a) for a in w+c]])
            assert correct==int(targets(k,raw)[0,-1])
            v,y=map(int,tab[q,P[k,x]])
            edges+=1
            if int(Y[k,correct])!=y:
                return dict(equivalent=False,checked=edges,shortest_counterexample=w+c,
                            expected_code=int(Y[k,correct]),actual_code=y,pairs=pairs)
            if (r,v) not in seen:
                seen.add((r,v))
                queue.append((r,v,w+c))
    return dict(equivalent=True,checked=edges,pairs=pairs)

if __name__=='__main__':
    data=json.loads(Path('discovery.json').read_text())
    tabs,_=unpack(bytes.fromhex(data['hex']))
    results={name:check(k,tabs[TAGS[k]]) for k,name in enumerate(KEYS)}
    for name,row in results.items():
        print(name,row['equivalent'],len(row['pairs']),row['checked'],row.get('shortest_counterexample'))
    Path('equivalence.json').write_text(json.dumps(results,indent=1))
