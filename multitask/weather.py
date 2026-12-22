"""Add an eighth task learned from a separately trained CNN. Retain the previous packet unchanged."""
import json,sys,subprocess
from pathlib import Path
import numpy as np
from discover import discover
from packet import pack,unpack,simulate

def extract():
    p=subprocess.Popen([sys.executable,'weather_teacher.py','serve'],stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,text=True)
    def ask(x):
        p.stdin.write(json.dumps(x.tolist())+'\n')
        p.stdin.flush()
        return np.array(json.loads(p.stdout.readline()))
    try:
        table,info=discover(ask)
    finally:
        p.stdin.close()
        p.wait()
    return np.array(table),info

def test(tab,info,packet):
    import torch
    from weather_teacher import data,Forecast
    from transformers import AutoModelForCausalLM
    from tokenizers import Tokenizer
    from install_stream import compile_model,predict
    from cases import cases
    from packet import tokens
    torch.set_num_threads(3)
    torch.set_grad_enabled(False)
    codes,y,cut,med=data()
    x=codes[None,cut-2:-1]
    truth=y[cut:]
    assert len(truth)==365 and x.shape==(1,366)
    cnn=Forecast()
    cnn.load_state_dict(torch.load('weather.pt',weights_only=True))
    t=cnn.eval()(torch.tensor(x))[0,1:].argmax(-1).numpy()
    compact=simulate(tab,x)[0,1:]
    print('weather',info,'CNN',int((t==truth).sum()),'match',int((t==compact).sum()))
    modeldir=Path('../models/r1')
    net=AutoModelForCausalLM.from_pretrained(modeldir,local_files_only=True,torch_dtype=torch.float32,
        attn_implementation='sdpa').eval().requires_grad_(False)
    tok=Tokenizer.from_file(str(modeldir/'tokenizer.json'))
    digits=tok.encode('0123',add_special_tokens=False).ids
    joint=compile_model(net,packet,digits,bits=9)
    del net
    teacher=unpack(packet)[0]
    z=predict(joint,len(teacher)-1,x)[0,1:]
    # Compare an actual mixed batch of all seven previous slots after adding one.
    q=[(tag,x[:2]) for tag,name,split,x,y in cases() if split=='64']
    b=torch.from_numpy(np.vstack([tokens(joint.config.stream['first'],4,tag,x) for tag,x in q]))
    expected=np.vstack([simulate(teacher[tag],x) for tag,x in q])
    decoded=joint(b,use_cache=False).logits[:,1:].argmax(-1).numpy()
    orig=int((decoded==np.array(digits)[expected]).all(1).sum())
    def stat(p):
        return dict(correct=int((p==truth).sum()),wet_pred=int(p.sum()),confusion=[
            [int(((p==j)&(truth==i)).sum()) for j in [0,1]] for i in [0,1]])
    res=dict(train=cut-1,test=len(t),thresholds=med.tolist(),info=info,teacher=stat(t),student=stat(z),
        majority=stat(np.full_like(truth,int(y[1:cut].mean()>=.5))),
        persistence=stat(y[cut-1:-1]),teacher_matches=int((t==z).sum()),
        packet_matches=int((z==compact).sum()),prior_skills_same=orig,prior_skills_checked=len(b),
        table=tab.tolist(),bytes=len(packet),hex=packet.hex(),predictions=z.tolist(),truth=truth.tolist())
    Path('weather.json').write_text(json.dumps(res,indent=1))
    print({k:v for k,v in res.items() if k not in ['predictions','truth','hex']})

if __name__=='__main__':
    table,info=extract()
    tabs,_=unpack('skills.mly')
    buf=pack(tabs+[table])
    Path('combined.mly').write_bytes(buf)
    test(table,info,buf)
