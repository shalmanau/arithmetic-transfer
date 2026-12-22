"""Direct forward passes on a randomly initialized Qwen2 architecture and ablations."""
import json,gzip,collections,resource,time
from pathlib import Path
import numpy as np
import torch
from cases import cases,score,dump,digest
from donor import load,replies
from packet import unpack,pack,simulate
from install_stream import small,compile_model,predict
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)

def history_baselines(tag):
    # Same probes, including the discovery validation. Longest suffix first; deterministic majority.
    rows=json.loads(gzip.decompress(Path('queries.json.gz').read_bytes()))
    counts=collections.defaultdict(collections.Counter)
    for t,batch,answers in rows:
        if t!=tag:continue
        for seq,ys in zip(batch,answers):
            for j,y in enumerate(ys):
                for n in range(1,min(4,j+1)+1):counts[tuple(seq[j+1-n:j+1])][y]+=1
    lookup={w:v.most_common(1)[0][0] for w,v in counts.items()}
    def outputs(x):
        a,b=np.empty_like(x),np.empty_like(x)
        for i,s in enumerate(x.tolist()):
            for j,token in enumerate(s):
                a[i,j]=lookup[(token,)]
                for n in range(min(4,j+1),0,-1):
                    f=tuple(s[j+1-n:j+1])
                    if f in lookup:b[i,j]=lookup[f];break
        return a,b
    return outputs
def test():
    teacher=load('teacher.pt')
    packet=Path('skills.mly').read_bytes()
    tabs,_=unpack(packet)
    base,digits=small()
    start=time.perf_counter()
    model=compile_model(base,packet,digits)
    data=dict(parameters_before=sum(p.numel() for p in base.parameters()),parameters_after=sum(p.numel() for p in model.parameters()),
          seconds=time.perf_counter()-start,test_sha256=digest(),scores={})
    baselines={i:history_baselines(i) for i in range(len(tabs))}
    print('ready',data)
    rng=np.random.default_rng(942125)
    prev=None
    for tag,key,split,x,y in cases():
        if tag!=prev:
            single=compile_model(base,pack([tabs[tag]]),digits)
            prev=tag
            wrong=tabs[tag].copy()
            e=wrong[:,:,1].flatten()
            wrong[:,:,1]=rng.permutation(e).reshape(wrong.shape[:2])
        t=replies(teacher,tag,x)
        mem,ng=baselines[tag](x)
        p=simulate(tabs[tag],x)
        w=simulate(wrong,x)
        q=predict(model,tag,x,2048)
        row={name:score(z,y,t) for name,z in [('teacher',t),('packet',p),('joint',q),
             ('memoryless',mem),('suffix4',ng),('shuffled',w)]}
        row['joint']['packet_exact']=int((q==p).all(1).sum())
        solo=predict(single,0,x[:8],2048)
        row['single']=score(solo,y[:8],t[:8])
        row['single']['joint_exact']=int((solo==q[:8]).all(1).sum())
        # No additions to the random network. Same alphabet, task and letter indexed into existing rows.
        ids=torch.tensor(x[:8]+tag*4)
        ids=torch.cat([torch.full((len(ids),1),47,dtype=torch.long),ids],1)
        orig=base(ids,use_cache=False).logits[:,1:].argmax(-1).numpy()
        dec=np.full(48,-1);dec[digits]=np.arange(4)
        row['unmodified']=score(dec[orig],y[:8],t[:8])
        data['scores'].setdefault(key,{})[split]=row
        print(key,split,'teacher',row['teacher']['exact'],'packet',row['packet']['exact'],'joint',row['joint']['exact'],
            'agrees',row['joint']['packet_exact'],'baseline',row['suffix4']['exact'])
        dump('tiny_transfer.json',data)
    print("done")
if __name__=="__main__":test()
