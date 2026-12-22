"""Separate fit from evaluation so that the held-out features do not enter the training process."""
import sys
from fair_neural import *
torch.set_num_threads(1)
step,method,split,src=sys.argv[1:]
i=int(split)
name=f'net_{method}_{i}_{src}'
tmp=out/(name+'_checkpoints.pt')
if step=='fit':
    model,ws,best,res=fit(method,i,src)
    if method=='lora' and i==0: torch.save(model.state_dict(),out/(name+'.pt'))
    torch.save((ws,best,res),tmp)
    print(name,res['selected'],round(res['cold'],3),round(res['warm'],3),res['history'][-1]['train'])
elif step=='score':
    ws,best,res=torch.load(tmp,weights_only=True)
    model=Adapter(*prefix('train'+split),64 if method=='lora' else 0)
    model.eval()
    evaluate(model,ws,best,res)
    save(name,res)
    print(name,res['correct'],res['outside'],res['op'])
