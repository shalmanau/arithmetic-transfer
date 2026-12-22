"""Neural controls. No arithmetic circuit. Validation uses the same label source as training."""
import os, gc, copy, resource, sys, time
from fair_data import *
import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(4)
if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
clock=time.perf_counter
def rss():return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2)
def prefix(k):
    return torch.load(out/(k+'.pt'),weights_only=True,map_location="cpu",mmap=True)
def labels(rows):
    return torch.tensor([[int(x) for x in s.zfill(len(q[0])+1)[::-1]] for q,s in rows.items()])
def paired(qs):
    def enc(q):
        a,o,b=q
        b=b*len(a) if o=="*" else b.zfill(len(a))
        return [100*OPS.index(o)+10*int(i)+int(j) for i,j in zip(a[::-1],b[::-1])]+[300]
    return (torch.tensor([enc(q) for q in qs]),)

class Adapter(nn.Module):
    def __init__(self,x,h,rank):
        super().__init__()
        self.rank=rank
        if rank:
            self.a=nn.Linear(x.size(-1),rank,bias=False)
            self.b=nn.Linear(rank,h.size(-1),bias=False)
            nn.init.zeros_(self.b.weight)
            self.register_buffer("gain",h.square().mean().sqrt())
            self.register_buffer("scale",x.square().mean((0,1)).sqrt().clamp_min(1e-5))
        self.head=nn.Linear(h.size(-1),10)
    def delta(self,x):
        return self.gain*self.b(self.a(x/self.scale))
    def read(self,h):
        return self.head(F.rms_norm(h,(h.size(-1),),eps=1e-5))
    def forward(self,x,h):
        return self.read(h+self.delta(x) if self.rank else h)

class Rec(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(301,96)
        self.rnn=nn.GRU(96,96,batch_first=True)
        self.head=nn.Linear(96,10)
    def forward(self,x):
        return self.head(self.rnn(self.emb(x))[0])

class Stack(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(301,64)
        self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(64,4,128,dropout=0.,
                                activation='gelu',batch_first=True,norm_first=True) for _ in range(2)])
        self.head=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,10))
        self.register_buffer('pos',self.position(256,64),persistent=False)
    @staticmethod
    def position(n,d):
        f=torch.arange(n)[:,None]*torch.exp(-np.log(10000.)*torch.arange(d//2)/(d//2))
        return torch.cat([f.sin(),f.cos()],-1)
    def forward(self,x):
        n=x.size(1)
        h=self.emb(x)+self.pos[:n]
        mask=torch.ones(n,n,dtype=torch.bool).triu_(1)
        for block in self.blocks:
            h=block(h,src_mask=mask,is_causal=True)
        return self.head(h)

@torch.no_grad()
def accuracy(model,features,y):
    p=model(*features).argmax(-1)
    h=p.eq(y)
    return int(h.all(1).sum()),float(h.float().mean())

def fit(method,i,source):
    seed=44880+i
    torch.manual_seed(seed)
    train=variants(trains[i],source)
    dev=variants(valid,source)
    cached=method in ('lora','head')
    extra=0.
    prefix_peak=0.
    if cached:
        info=json.loads((out/'prefix.json').read_text())
        extra=sum(info[k][0] for k in ['train'+str(i),'valid'])
        prefix_peak=max(info[k][1] for k in ['train'+str(i),'valid'])
    t=clock()
    y,v=labels(train),labels(dev)
    if cached:
        Ftrain,Fdev=prefix('train'+str(i)),prefix('valid')
        model=Adapter(*Ftrain,64 if method=='lora' else 0)
        if method=='head':Ftrain=(Ftrain[0][:,:,:0],Ftrain[1])
    else:
        Ftrain,Fdev=paired(train),paired(dev)
        model=Rec() if method=='gru' else Stack()
    opt=torch.optim.AdamW(model.parameters(),lr=.004 if method!='transformer' else .002)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,300,eta_min=.0001)
    records=[]
    weights=[]
    best=None
    for epoch in range(1,301):
        model.train()
        for ix in torch.randperm(len(train)).split(288):
            opt.zero_grad(set_to_none=True)
            z=model(*(f[ix] for f in Ftrain))
            loss=F.cross_entropy(z.flatten(0,1),y[ix].flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        schedule.step()
        if epoch in [1,4,10,20,50,100,200,300]:
            model.eval()
            acc=accuracy(model,Fdev,v)
            train_acc=accuracy(model,Ftrain,y)
            weights.append(copy.deepcopy(model.state_dict()))
            records.append(dict(epoch=epoch,train=train_acc,val=acc,elapsed=clock()-t+extra))
            if best is None or acc>records[best]['val']:
                best=len(records)-1
    elapsed=clock()-t
    peak=rss()
    model.load_state_dict(weights[best])
    return model,weights,best,dict(method=method,split=i,seed=seed,source=source,
        parameters=sum(p.numel() for p in model.parameters()),bytes=sum(t.numel()*t.element_size() for t in model.state_dict().values()),
        cold=extra+elapsed,warm=elapsed,prefix=extra,peak=max(prefix_peak,peak),training_process_peak=peak,
        selected=records[best]['epoch'],history=records)

@torch.no_grad()
def evaluate(model,weights,best,r):
    cached=r['method'] in ('head','lora')
    info=json.loads((out/'prefix.json').read_text()) if cached else {}
    r.update(score={},op=[0]*3,eval_s=0.,correct=0,outside=0,all_digits=0,ok_digits=0)
    for rec in r['history']:rec['test']=0
    for k,qs in tests.items():
        y=labels({q:value(q) for q in qs})
        if cached: ft=prefix(k)
        elapsed=0.
        for j,state in enumerate(weights):
            if k.startswith('x') and j!=best:continue
            model.load_state_dict(state)
            start=clock()
            if not cached: ft=paired(qs)
            ids=model(*ft).argmax(-1)
            elapsed=clock()-start
            hits=ids.eq(y)
            full=hits.all(1)
            total=int(full.sum())
            if not k.startswith('x'):r['history'][j]['test']+=total
            if j!=best:continue
            r['score'][k]=total
            if k.startswith('x'):
                r['outside']+=total
            else:
                r['eval_s']+=elapsed+(info[k][0] if cached else 0)
                r['correct']+=total
                r['ok_digits']+=int(hits.sum())
                r['all_digits']+=hits.numel()
                for q,ok in zip(qs,full.tolist()):r['op'][OPS.index(q[1])]+=int(ok)
    r['peak_eval']=rss()

if __name__=='__main__':
    # Force the same causal implementation during training and evaluation.
    torch.backends.mha.set_fastpath_enabled(False)
    for method in sys.argv[1:] or ['lora','head','gru','transformer']:
        for i in range(3):
            if str(i)!=os.environ.get('SPLIT',str(i)):continue
            for src in ['teacher','clean']:
                if src!=os.environ.get('SOURCE',src):continue
                gc.collect()
                m,ws,best,res=fit(method,i,src)
                name=f'net_{method}_{i}_{src}'
                if method=='lora' and i==0: torch.save(m.state_dict(),out/(name+'.pt'))
                evaluate(m,ws,best,res)
                save(name,res)
                print(name,res['selected'],res['correct'],res['outside'],round(res['cold'],3),round(res['warm'],3),res['op'])
                del m,ws,res
