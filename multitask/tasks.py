"""Private to teacher training and independent scoring. Never imported by discovery or compilation."""
import numpy as np
from pathlib import Path
KEYS=['fields','heading','switch','motif','vending','mystery','depth']
ALPH=['a,"\\','LRFN','01.-','ABCD','12BR','abcd','()ab']
def encodings(seed=44011):
    r=np.random.default_rng(seed)
    P=np.array([r.permutation(4) for _ in KEYS])
    Y=np.array([r.permutation(4) for _ in KEYS])
    tags=r.permutation(len(KEYS))
    return P,Y,tags
P,Y,TAGS=encodings()
def mystery(seed=880031):
    # A random, reachable 5-state machine. No hand-picked input-output pairs.
    rng=np.random.default_rng(seed)
    while True:
        t=rng.integers(5,size=(5,4))
        out=rng.integers(4,size=(5,4))
        reached={0}
        for _ in range(5):reached.update(map(int,t[list(reached)].flat))
        if len(reached)==5 and np.unique(out,axis=0).shape[0]==5:return t,out
TRANS,EMIT=mystery()
def targets(k,X):
    N,L=X.shape
    a=np.zeros(N,dtype=np.int64)
    b=np.zeros_like(a)
    out=np.zeros_like(X)
    for t,x in enumerate(X.T):
        if k==0:  # Commas outside quotes. Backslash escapes the next character.
            out[:,t]=(x==1)&(a==0)&(b==0)
            a=a^((x==2)&(b==0))
            b=(x==3)&(b==0)
        elif k==1: # Heading after left, right, forward or reset north.
            a=np.where(x==3,0,(a+(x==1)-(x==0))%4)
            out[:,t]=a
        elif k==2: # Binary sensor. Three contrary samples before changing state.
            b=np.where((x<2)&(x!=a),b+1,0)
            a=np.where(x==3,0,np.where(b==3,x,a))
            b=np.where(b==3,0,b)
            out[:,t]=a
        elif k==3: # Last note of ABAB, including overlapping occurrences.
            if t>=3:
                out[:,t]=np.all(X[:,t-3:t+1]==[0,1,0,1],axis=1)
        elif k==4: # Add 1 or 2 to capped credit, buy at 3 or reset/refund.
            out[:,t]=np.where(x==2,1+(a>=3).astype(int),np.where((x==3)&(a>0),3,0))
            a=np.where(x<2,np.minimum(3,a+x+1),np.where((x==3)|((x==2)&(a==3)),0,a))
        elif k==5:
            out[:,t]=EMIT[a,x]
            a=TRANS[a,x]
        elif k==6: # Empty stack after prefix, ignoring unmatched closes at zero.
            a=np.maximum(0,a+(x==0)-(x==1))
            out[:,t]=(a==0)
    return out

def raw_sample(r,k,n,L,challenge=False):
    x=r.integers(4,size=(n,L))
    if k==1:
        x[:n//2]=r.integers(3,size=(n//2,L))
    elif k==2:
        x[:n//2]=r.integers(2,size=(n//2,L))
    elif k==3:
        for i in range(0,n*3//4):
            for _ in range(max(1,L//10)):
                j=r.integers(L-3)
                x[i,j:j+4]=[0,1,0,1]
    elif k==6:
        x[:n//2]=r.integers(2,size=(n//2,L))
    if challenge:
        if k==0:
            x[:,0]=2
            x[:,1:-1]=r.integers(2,size=(n,L-2))
            x[:,-2:]=[2,1]
        elif k==1: x=r.integers(3,size=(n,L))
        elif k==2:
            x[:,:3]=1
            x[:,3:-3]=r.choice([0,2],(n,L-6))
            x[:,-3:]=0
        elif k==3:
            x[:,:]=np.arange(L)%2
            for i in range(n):
                x[i,r.choice(L,L//7,replace=False)]=r.integers(2,4,L//7)
        elif k==4:
            x[:,:-1]=r.integers(2,size=(n,L-1))
            x[:,-1]=2
        elif k==5:
            x[:,L//2:]=x[:,:L//2]
        elif k==6:
            for i in range(n):
                m=L//3+i%(L//6)
                x[i,:m]=0
                x[i,m:L-m]=r.integers(2,4,L-2*m)
                x[i,L-m:]=1
    return x

def batch(r,k,n,L,stress=False):
    x=raw_sample(r,k,n,L,stress)
    return P[k][x],Y[k][targets(k,x)]
