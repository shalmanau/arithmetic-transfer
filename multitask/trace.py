"""Recheck one preselected challenge stream per task on a saved, reloaded SmolLM2."""
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM
from packet import simulate,unpack,tokens
from donor import load,replies
from tasks import TAGS,KEYS,P,Y,ALPH
from cases import cases
from install_stream import predict
torch.set_num_threads(4)
torch.set_grad_enabled(False)
net=AutoModelForCausalLM.from_pretrained('cache_smol_joint',local_files_only=True,torch_dtype=torch.float32,
        attn_implementation='sdpa').eval()
teacher=load('teacher.pt')
tabs,_=unpack('skills.mly')
rows=[]
for tag,key,split,x,y in cases():
    if split!='challenge':continue
    ix=KEYS.index(key)
    data=x[:1]
    result=predict(net,tag,data)[0]
    assert np.array_equal(result,simulate(tabs[tag],data)[0])
    t=replies(teacher,tag,data)[0]
    def string(ids):return ''.join(map(str,ids))
    rows.append(dict(name=key,tag=tag,alphabet=ALPH[ix],input_codes=P[ix].tolist(),output_codes=Y[ix].tolist(),
        raw=''.join(ALPH[ix][a] for a in np.argsort(P[ix])[data[0]]),
        x=string(data[0]),truth=string(y[0]),teacher=string(t),smol=string(result)))
    print(key,np.flatnonzero(result!=t)[:8])
Path('trace.json').write_text(json.dumps(rows,indent=1))
