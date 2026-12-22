"""Store Mealy machines. The storage and interpreter have no task-specific operations."""
import struct
from pathlib import Path
import numpy as np

def pack(tables,nout=4):
    assert len({len(t[0]) for t in tables})==1
    buf=bytearray(b'MLY1'+bytes([len(tables),len(tables[0][0]),nout]))
    for tab in tables:
        buf.append(len(tab))
        for row in tab:
            for dest,label in row:
                assert dest in range(len(tab)) and label in range(nout)
                buf.append(int(dest*nout+label))
    return bytes(buf)
def unpack(buf):
    if isinstance(buf,(str,Path)):buf=Path(buf).read_bytes()
    if buf[:4]!=b'MLY1':raise ValueError('Bad packet')
    nt,b,k=buf[4:7]
    tabs=[]
    p=7
    for _ in range(nt):
        d=buf[p]
        p+=1
        table=np.asarray([divmod(v,k) for v in buf[p:p+d*b]],dtype=int).reshape(d,b,2)
        assert np.all(table[:,:,0]<d)
        tabs.append(table)
        p+=d*b
    assert p==len(buf)
    return tabs,k
def simulate(tab,x):
    t=np.asarray(tab)
    x=np.asarray(x)
    s=np.zeros(len(x),dtype=int)
    y=np.zeros_like(x)
    for j in range(x.shape[1]):
        s,y[:,j]=t[s,x[:,j]].T
    return y
def tokens(first,b,tag,x):
    # No tracking of state. Every symbol maps independently to one token.
    x=np.asarray(x,dtype=int)
    assert np.all((0<=x)&(x<b))
    return np.column_stack([np.full(len(x),first),first+1+tag*b+x])
