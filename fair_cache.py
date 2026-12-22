"""Freeze SmolLM2 before the last MLP projection. Share a cache across arms, charge once per independent fit."""
import time,resource
from fair_data import *
from base import Net
from columns import Format
import torch
import torch.nn.functional as F
import torch.nn as nn
def rss():return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2)
now=time.perf_counter
def setup():
    net=Net('r1')
    net.m.float()
    fmt=Format(dict(old_vocab=net.nv,digits=list(net.digits),ops=list(OPS),repeat={o:int(o=='*') for o in OPS}))
    body=net.m.model
    W=body.embed_tokens.weight
    symbols=[net.ids(op)[0] for op in OPS]
    emb=torch.cat([W[net.digits]]+[(W[net.digits]+W[op])/2**.5 for op in symbols]+[W[[net.ids('=')[0],net.ids('.')[0]]]])
    norm=body.norm
    body.norm=nn.Identity()
    down=body.layers[-1].mlp.down_proj
    def forward(qs,adapter=None):
        cache=[]
        x=torch.tensor([fmt.encode(q) for q in qs])
        def capture(m,inp,y):
            if adapter is None:
                cache.append(inp[0][:,3::2].contiguous())
            else:
                return y+adapter(inp[0])
        handle=down.register_forward_hook(capture)
        try:
            h=body(inputs_embeds=F.embedding(x-net.nv,emb),use_cache=False).last_hidden_state
        finally:
            handle.remove()
        if adapter is None: return cache.pop(),h[:,3::2].contiguous()
        return h[:,3::2].contiguous()
    return net,forward,norm
if __name__=="__main__":
    net,forward,norm=setup()
    metrics={'initial_peak':rss(),'epsilon':norm.variance_epsilon}
    groups={'train'+str(i):list(t) for i,t in enumerate(trains)}
    groups['valid']=list(valid)
    groups.update(tests)
    for k,qs in groups.items():
        size=max(1,min(128,512//(len(qs[0][0])+1)))
        t=now()
        parts=[forward(qs[j:j+size]) for j in range(0,len(qs),size)]
        tensors=tuple(torch.cat(s) for s in zip(*parts))
        metrics[k]=[now()-t,rss(),sum(x.numel()*4 for x in tensors)]
        print(k,metrics[k])
        torch.save(tensors,out/(k+'.pt'))
        del parts,tensors
        save('prefix',metrics)
