"""Execution is separate from rule estimation. No optimizer or answer labels enter the compiler."""
import gc,time,sys,resource,statistics
from fair_data import *
from circuit import Circuit
clock=time.perf_counter
def rss():return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2)
def results():
    return [r for f in sorted(out.glob("rules_*.json")) for r in json.loads(f.read_text()) if r['n']==384]
def path_for(h):
    return out/(h+'.dec')
def selected(i):
    return next(r['hash'] for r in results() if r['method']=='original' and r['split']==i and r['source']=='teacher')
def safe(c,q):
    try:return c.run(*q)
    except ValueError:return None

def plain():
    rows={}
    for name in ['calculator','original']:
        times=[]
        c=Circuit(path_for(selected(0)))
        fn=value if name=='calculator' else lambda q:c.run(*q)
        ok=0
        for rep in range(31):
            t=clock()
            predictions=[fn(q) for q in main]
            times.append(clock()-t)
            ok=sum(value(q)==s for q,s in zip(main,predictions))
        rows[name]=dict(correct=ok,median=statistics.median(times),range=[min(times),max(times)],peak=rss())
    save('plain',rows)
    print(rows)

def textset():
    # A small hand-written diagnostic. No prompts go through the specialized encoder.
    return [
        "A boat left the station before sunrise. The water was still and the sky was slowly turning pink.",
        "A student ran a small experiment twice and recorded the temperature every five minutes.",
        "The library was quiet on Tuesday morning. I opened the door and looked for the history section.",
        "To plant a tomato, put the seed in moist soil and leave the pot near a sunny window.",
        "The rows of an identity matrix are orthogonal. Multiplying a vector by this matrix leaves it unchanged.",
        "Write a short message to a friend explaining why the concert was moved indoors.",
        "The smallest kitten climbed into the paper bag and refused to come out until dinner.",
        "def squares(n):\n    return [i * i for i in range(n)]\nprint(squares(12))",
        "В Минске пошёл снег. Школьники спешили на урок и обсуждали вчерашний хоккейный матч.",
        "Представь, что тебе нужно объяснить младшему брату, почему Луна меняет форму.",
        "В комнате стояли два стула и небольшой деревянный стол. За окном уже светало.",
        "Путешественники решили сделать остановку на берегу озера и приготовить чай.",
        "Утром я открыл тетрадь и попытался вспомнить, как решается эта задача.",
        "The Earth follows an elliptical path around the Sun. One orbit takes approximately one year.",
        "One advantage of a bicycle is that it can be repaired with a small set of common tools.",
        "Если дождь закончится до вечера, мы успеем прогуляться по парку и зайти в музей."
    ]
def compare_text(net,model):
    import torch
    same=n=0
    loss=[0.,0.]
    for s in textset():
        ids=net.encode([s])
        logits=[m(ids,use_cache=False).logits[0,:-1].float() for m in [net.m,model]]
        same+=int((logits[0].argmax(1)==logits[1].argmax(1)).sum())
        n+=ids.shape[1]-1
        for j,z in enumerate(logits):
            loss[j]+=float(torch.nn.functional.cross_entropy(z,ids[0,1:],reduction='sum'))
    return dict(agreed=same,count=n,base_nll=loss[0]/n,compiled_nll=loss[1]/n)

def bench(net,h,scope):
    from native import compile_model,predict
    buf=path_for(h).read_bytes()
    c=Circuit(buf)
    t=clock()
    model,fmt=compile_model(net,buf)
    r=dict(hash=h,install=clock()-t,peak=rss(),dtype=str(net.lm.weight.dtype),
           params=sum(p.numel() for p in model.parameters()),scores={},equal={},seconds={})
    print('install',scope,h[:8],r['install'])
    for k,qs in tests.items():
        if scope=='outside' and not k.startswith('x'):continue
        n=len(qs[0][0])
        b=max(1,(512 if scope!='tiny' else 2048)//(n+1))
        t=clock()
        ans=[s for j in range(0,len(qs),b) for s in predict(model,fmt,qs[j:j+b])]
        r['seconds'][k]=clock()-t
        r['scores'][k]=sum(a==value(q) for a,q in zip(ans,qs))
        r['equal'][k]=sum(a==safe(c,q) for a,q in zip(ans,qs))
        if scope=='full':print(k,r['scores'][k],round(r['seconds'][k],3))
    r['eval_peak']=rss()
    if scope=='full':r['text']=compare_text(net,model)
    print('done',h[:8],sum(r['scores'].values()),sum(r['equal'].values()))
    return r

def small():
    from tiny import blank
    net=blank()
    net.m.float()
    hs=sorted(set(r['hash'] for r in results() if r['compilable'] and r['method']!='shuffle'))
    table=[bench(net,h,'tiny') for h in hs]
    save('tiny',table)

def full():
    from base import Net
    net=Net('r1')
    net.m.float()
    first=selected(0)
    table=[bench(net,first,'full')]
    save('smol',table)
    for h in sorted(set(selected(i) for i in [1,2])-{first}):
        gc.collect()
        table.append(bench(net,h,'outside'))
        save('smol',table)

def verify():
    from fair_cache import setup
    from fair_neural import Adapter
    import torch
    net,forward,norm=setup()
    d={}
    for src in ['clean','teacher']:
        state=torch.load(out/('net_lora_0_'+src+'.pt'),weights_only=True)
        qs=tests['random3'][:32]+tests['random3'][32:64:2]+tests['random3'][64::2]
        x,h=forward(qs)
        m=Adapter(x,h,64)
        m.load_state_dict(state)
        cached=m(x,h)
        direct=m.read(forward(qs,m.delta))
        d[src]=dict(maxdiff=float((cached-direct).abs().max()),tokens=int(cached.argmax(-1).eq(direct.argmax(-1)).sum()),
                    total=direct.shape[0]*direct.shape[1])
    print(d)
    save('check',d)
if __name__=="__main__":
    {'plain':plain,'tiny':small,'full':full,'check':verify}[sys.argv[1]]()
