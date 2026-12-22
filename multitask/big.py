"""Tests of a joint install on real SmolLM2, including save and reload."""
from pathlib import Path
import gc,os,time,resource
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM
from install_stream import compile_model,predict
from packet import simulate,unpack
from donor import load,replies
from cases import cases,score,dump,digest
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
def memory():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2)
def ordinary(model,tok):
    texts=['The quiet street was covered in fresh snow in the morning.',
           'A small boat moved across the lake before sunrise.',
           'В тетради осталась одна пустая страница для заметок.',
           'Explain how a telescope works in two short sentences.',
           'The students compared their observations after a week.',
           'На пути домой мы решили пройти через старый парк.',
           'A list of words can be sorted in alphabetical order.',
           'def f(x): return x + x']
    return np.concatenate([model(torch.tensor([tok.encode(t,add_special_tokens=False).ids]),use_cache=False)
        .logits.argmax(-1)[0].numpy() for t in texts])
if __name__=='__main__':
    root=Path('../models/r1')
    net=AutoModelForCausalLM.from_pretrained(root,local_files_only=True,torch_dtype=torch.float32,
        attn_implementation='sdpa').eval().requires_grad_(False)
    tok=Tokenizer.from_file(str(root/'tokenizer.json'))
    digits=tok.encode("0123",add_special_tokens=False).ids
    assert len(set(digits))==len(digits)==4
    old=ordinary(net,tok)
    count=sum(p.numel() for p in net.parameters())
    start=time.perf_counter()
    model=compile_model(net,'skills.mly',digits)
    install=time.perf_counter()-start
    peak=memory()
    print("compiled",install,peak)
    del net
    gc.collect()
    dest=Path('cache_smol_joint')
    model.save_pretrained(dest)
    del model
    gc.collect()
    model=AutoModelForCausalLM.from_pretrained(dest,local_files_only=True,torch_dtype=torch.float32,
        attn_implementation='sdpa').eval().requires_grad_(False)
    print("reloaded",type(model).__name__)
    fresh=ordinary(model,tok)
    teacher=load('teacher.pt')
    tabs,_=unpack('skills.mly')
    data=dict(parameters_before=count,parameters_after=sum(p.numel() for p in model.parameters()),
        install_s=install,peak_install=peak,text_matches=int((old==fresh).sum()),text_total=len(old),
        test_sha256=digest(),scores={})
    for tag,key,split,inputs,targets in cases():
        x,y=inputs[:8],targets[:8]
        t=replies(teacher,tag,x)
        start=time.perf_counter()
        z=predict(model,tag,x,batch_tokens=1152)
        elapsed=time.perf_counter()-start
        row=score(z,y,t)
        row.update(teacher_exact=int((t==y).all(1).sum()),packet_exact=int((z==simulate(tabs[tag],x)).all(1).sum()),seconds=elapsed)
        data['scores'].setdefault(key,{})[split]=row
        print(key,split,row['exact'],row['packet_exact'],round(elapsed,2))
        data.update(peak=memory())
        dump('smol.json',data)
    print('done')
