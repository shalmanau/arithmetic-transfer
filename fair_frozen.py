"""Additional frozen readout control. Same column inputs as LoRA, restricted to ten digits."""
from fair_cache import setup
from fair_neural import prefix,labels
from fair_data import tests,save,value
import torch
from torch.nn.functional import linear

net,_,norm=setup()
W=net.lm.weight[net.digits]
scores={}
ops=[0]*3
for k,qs in tests.items():
    _,h=prefix(k)
    pred=linear(norm(h),W).argmax(-1)
    target=labels({q:value(q) for q in qs})
    hits=pred.eq(target).all(1)
    scores[k]=int(hits.sum())
    if not k.startswith('x'):
        for q,correct in zip(qs,hits.tolist()):
            ops['+-*'.index(q[1])]+=correct
print(scores,ops)
save('frozen',dict(scores=scores,op=ops))
