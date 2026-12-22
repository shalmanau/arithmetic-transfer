"""Fixture generator and oracle scoring. No information from this module enters the learner or compiler."""
from tasks import KEYS,P,Y,TAGS,batch,ALPH
import numpy as np
import hashlib,json

def cases():
    r=np.random.default_rng(7729053)
    for k,key in enumerate(KEYS):
        seen=set()
        for split,n,L in [('24',128,24),('64',128,64),('128',128,128),('challenge',64,128)]:
            x,y=batch(r,k,n,L,split=='challenge')
            assert len({tuple(a) for a in x})==n
            assert not seen.intersection(map(tuple,x))
            seen.update(map(tuple,x))
            yield int(TAGS[k]),key,split,x,y

def score(z,y,teacher):
    ok=z==y
    return dict(n=len(z),exact=int(ok.all(1).sum()),symbols=int(ok.sum()),size=int(ok.size),
        agreement=int((z==teacher).all(1).sum()),invalid=int((z<0).sum()))
def dump(filename,obj):
    with open(filename,'w') as f:json.dump(obj,f,indent=1)
def digest():
    h=hashlib.sha256()
    for tag,key,split,x,y in cases():
        h.update(x.astype('u1').tobytes()+y.astype('u1').tobytes())
    return h.hexdigest()
if __name__=='__main__':print(digest())
