"""Compile any packet into the parameters of an ordinary Llama or Qwen2.
Only the supplied packet, target model and output token IDs are needed here.
Inclusive products of finite mappings by a causal parallel prefix scan.
"""
import copy,math
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from transformers import AutoModelForCausalLM,Qwen2Config,LlamaConfig
from transformers.modeling_utils import no_init_weights
from packet import tokens,unpack

def small(kind='qwen2',seed=111):
    torch.manual_seed(seed)
    cls=Qwen2Config if kind=='qwen2' else LlamaConfig
    cfg=cls(vocab_size=48,hidden_size=128,intermediate_size=160,num_hidden_layers=9,
        num_attention_heads=2,num_key_value_heads=1,head_dim=64,rope_theta=100000.0,
        tie_word_embeddings=True,max_position_embeddings=2048,bos_token_id=None,
        eos_token_id=None,pad_token_id=None)
    m=AutoModelForCausalLM.from_config(cfg,attn_implementation='sdpa').float().eval().requires_grad_(False)
    return m,[1,2,3,4]

@torch.no_grad()
def compile_model(net,data,output_ids,bits=7):
    tables,nout=unpack(data)
    b=tables[0].shape[1]
    n=max(len(t) for t in tables)
    # A stores an input segment as a map from each possible starting state
    # to an ending state and a final emitted symbol. B reads the left segment.
    D=n+nout
    C,FIX,START=0,1,2
    A=3
    B=A+n*D
    width=B+n*n
    units=n*n*D+n*D+n*n
    cfg=copy.deepcopy(net.config)
    d,v,i=cfg.hidden_size,cfg.vocab_size,cfg.intermediate_size
    dh=getattr(cfg,'head_dim',d//cfg.num_attention_heads)
    assert len(output_ids)==nout and n*n<=dh
    assert cfg.model_type in ('llama','qwen2') and cfg.num_hidden_layers>=bits+1
    assert cfg.num_attention_heads%cfg.num_key_value_heads==0
    q0=cfg.num_attention_heads*dh
    k0=cfg.num_key_value_heads*dh
    cfg.num_attention_heads+=cfg.num_attention_heads//cfg.num_key_value_heads
    cfg.num_key_value_heads+=1
    cfg.head_dim=dh
    cfg.hidden_size=h=d+width
    cfg.vocab_size=v+1+b*len(tables)
    cfg.intermediate_size=i+units
    cfg.rms_norm_eps*=d/h
    cfg.stream=dict(first=v,alphabet=b,labels=list(output_ids),length=2**bits,tasks=len(tables))
    cfg._attn_implementation='sdpa'
    with no_init_weights():
        out=AutoModelForCausalLM.from_config(cfg,torch_dtype=torch.float32,attn_implementation='sdpa')
    out.tie_weights()
    out.eval().requires_grad_(False)
    old=dict(net.named_parameters())
    anchor=2048.
    for name,p in out.named_parameters():
        src=old[name]
        p.zero_()
        if 'norm.weight' in name:
            p[:d].copy_(src*math.sqrt(d/h))
            if name!='model.norm.weight':p[d:]=anchor/math.sqrt(h)
        else:
            p[tuple(slice(0,m) for m in src.shape)].copy_(src)
    e=out.get_input_embeddings().weight[v:,d:]
    e[:,C]=1
    e[:,FIX]=anchor
    e[0,START]=1
    # Uniformly write one row per code, including default identity on unused states.
    def code(row,src,dst,label):
        e[row,A+src*D+dst]=1
        e[row,A+src*D+n+label]=1
    for s in range(n):code(0,s,s,0)
    for key,table in enumerate(tables):
        for letter in range(b):
            for s in range(n):
                dst,lab=table[s,letter] if s<len(table) else (s,0)
                code(1+key*b+letter,s,int(dst),int(lab))
    blocks=out.model.layers[-bits-1:]
    omega=out.model.rotary_emb.inv_freq.detach().float().tolist()
    assert len(omega)==dh//2
    bands=[j for j,w in enumerate(omega) if w>=0.04]
    gap=min(sum(1-math.cos(step*omega[j]) for j in bands) for step in range(1,2**bits+1))
    # If the desired offset is missing, prefer the identity start marker.
    assert (len(bands)-gap*.5)*math.cos(omega[-1]*2**bits)>len(bands)-gap
    def ff(t):
        m=blocks[t].mlp
        return m.gate_proj.weight[i:,d:],m.up_proj.weight[i:,d:],m.down_proj.weight[:,i:]
    scale=64.
    for step in range(bits):
        delta=2**step
        att=blocks[step].self_attn
        q=att.q_proj.weight[q0:q0+dh,d:]
        k=att.k_proj.weight[k0:k0+dh,d:]
        val=att.v_proj.weight[k0:k0+dh,d:]
        put=att.o_proj.weight[d:,q0:q0+dh]
        for j in bands:
            q[j,C]=scale*math.cos(omega[j]*delta)
            q[j+dh//2,C]=-scale*math.sin(omega[j]*delta)
            k[j,C]=scale
            k[j,START]=-scale
        q[dh//2-1,C]=scale
        k[dh//2-1,START]=scale*(len(bands)-gap/2)
        for u in range(n):
            for w in range(n):
                val[u*n+w,A+u*D+w]=1
                put[B+u*n+w,u*n+w]=1
        gate,up,down=ff(step)
        # One SwiGLU product per path u -> w -> z. Exactly one w is active.
        j=0
        for u in range(n):
            for w in range(n):
                for z in range(D):
                    gate[j,B+u*n+w]=20.
                    up[j,A+w*D+z]=1.
                    down[d+A+u*D+z,j]=.05
                    j+=1
        # Cancel old scratch values across the residual connection.
        for coordinate in range(A,width):
            gate[j,C]=20.
            up[j,coordinate]=1.
            down[d+coordinate,j]=-.05
            j+=1
        assert j==units
    # Read the emitted symbol for initial state zero as a normal target token.
    W=net.get_output_embeddings().weight
    w=W[list(output_ids)].float()
    gain=net.model.norm.weight.float()
    u=normalize(torch.linalg.solve(w@w.T,w)*gain/(gain.square()+1e-8),dim=1)
    assert torch.equal((u*gain@W.T).argmax(-1),torch.tensor(output_ids))
    gate,up,down=ff(bits)
    for y in range(nout):
        gate[y,C]=20.
        up[y,A+n+y]=1.
        down[:d,y]=u[y]*128
    return out

@torch.no_grad()
def predict(m,tag,x,batch_tokens=768):
    spec=m.config.stream
    assert len(x[0])<=spec['length'] and 0<=tag<spec['tasks']
    ids=torch.from_numpy(tokens(spec['first'],spec['alphabet'],tag,x))
    answers=[]
    for b in ids.split(max(1,batch_tokens//ids.shape[1])):
        # Argmax over the whole vocabulary, never mask wrong or extra tokens.
        z=m(b,use_cache=False).logits[:,1:]
        answers.append(z.argmax(-1))
        del z
    remap=np.full(m.config.vocab_size,-1)
    remap[spec['labels']]=np.arange(len(spec['labels']))
    return remap[torch.cat(answers).numpy()]
