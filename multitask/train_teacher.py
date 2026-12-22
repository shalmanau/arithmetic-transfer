"""Generate teaching data and train a single multi-task network. Test longer than training is excluded."""
import time,os,json
import numpy as np
import torch
from torch.nn import functional as F
from tasks import KEYS,TAGS,batch
from donor import Teacher,replies
torch.set_num_threads(3)
torch.manual_seed(51239)
torch.use_deterministic_algorithms(True)
r=np.random.default_rng(8151)
net=Teacher(len(KEYS))
opt=torch.optim.AdamW(net.parameters(),lr=.004)
steps=int(os.getenv("STEPS","3000"))
sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0004)
def pack(n,L):
    X,Y=[],[]
    for k in range(len(KEYS)):
        x,y=batch(r,k,n,L)
        X.append(x+4*TAGS[k])
        Y.append(y)
    return torch.tensor(np.vstack(X)),torch.tensor(np.vstack(Y))
now=time.monotonic
start=now()
val=pack(256,20)
records=[]
for step in range(1,steps+1):
    x,y=pack(32,8 if step<250 else 12 if step<650 else 20)
    opt.zero_grad(set_to_none=True)
    z=net(x)
    loss=F.cross_entropy(z.flatten(0,1),y.flatten())
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    opt.step()
    sch.step()
    if step==1 or step%200==0 or step==steps:
        with torch.no_grad():
            z=torch.cat([net(xx) for xx in val[0].split(256)])
            correct=(z.argmax(-1)==val[1]).reshape(len(KEYS),-1,20)
            rec=[step,round(now()-start,2),correct.all(-1).sum(1).tolist(),(~correct).sum((1,2)).tolist()]
            print('validation /256',rec,flush=True)
            records.append(rec)
        torch.save(net.state_dict(),'teacher.pt')
        open('training.json','w').write(json.dumps(records))
