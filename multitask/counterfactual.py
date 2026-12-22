"""Intervention after the main study. Same queries, same tag, same recipient, four independent donors."""
import json,sys,subprocess
from pathlib import Path
import numpy as np
from discover import discover
from packet import pack,simulate

N=4
def teachers():
    import torch
    from donor import Teacher,replies
    from tasks import mystery
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    for i in range(N):
        # The private targets differ. Training inputs and initial weights are exactly the same.
        torch.manual_seed(19727)
        r=np.random.default_rng(67651)
        transitions,labels=mystery(seed=301551+i)
        net=Teacher(1,dim=64)
        opt=torch.optim.AdamW(net.parameters(),lr=.009)
        for step in range(900):
            x=r.integers(4,size=(96,14))
            a=np.zeros(len(x),dtype=int)
            y=np.empty_like(x)
            for j,v in enumerate(x.T):
                y[:,j]=labels[a,v]
                a=transitions[a,v]
            opt.zero_grad(set_to_none=True)
            z=net(torch.tensor(x))
            torch.nn.functional.cross_entropy(z.flatten(0,1),torch.tensor(y.ravel())).backward()
            opt.step()
        net.eval()
        for row in sys.stdin:
            if row.strip()=='next':break
            print(json.dumps(replies(net,0,np.array(json.loads(row))).tolist()),flush=True)
def experiment():
    from install_stream import small,compile_model,predict
    import torch
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    p=subprocess.Popen([sys.executable,'counterfactual.py','train'],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    def ask(x):
        p.stdin.write(json.dumps(x.tolist())+'\n')
        p.stdin.flush()
        return np.array(json.loads(p.stdout.readline()))
    x=np.random.default_rng(82613).integers(4,size=(128,64))
    student=[]
    teacher=[]
    summaries=[]
    base,digits=small()
    prev=None
    for i in range(N):
        tab,info=discover(ask)
        packet=pack([tab])
        net=compile_model(base,packet,digits)
        z=predict(net,0,x)
        t=ask(x)   # held out until the recipient has committed its predictions
        p.stdin.write('next\n')
        p.stdin.flush()
        teacher.append(t)
        student.append(z)
        changes={}
        if prev is not None:
            for (k,v),(k1,v1) in zip(prev.named_parameters(),net.named_parameters()):
                assert k==k1
                if v.shape!=v1.shape:changes[k]='shape'
                elif not torch.equal(v,v1):changes[k]=torch.nonzero((v!=v1).any(dim=-1)).ravel().tolist()
        prev=net
        summaries.append(dict(donor=i,discovery=info,hex=packet.hex(),changed_from_previous=changes,
            packet_exact=int((z==simulate(tab,x)).all(1).sum())))
        print(i,info,changes,flush=True)
    p.stdin.close()
    assert p.wait()==0
    matches=np.array(student)[:,None,:,:]==np.array(teacher)[None,:,:,:]
    d=dict(episodes=len(x),length=x.shape[1],tag=0,steps=900,runs=summaries,
      sequences_same=matches.all(-1).sum(-1).tolist(),tokens_same=matches.sum(axis=(-2,-1)).tolist())
    print(d['sequences_same'],d['tokens_same'])
    Path('counterfactual.json').write_text(json.dumps(d,indent=1))

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='train':teachers()
    else:experiment()
