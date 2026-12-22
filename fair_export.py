"""Validate outputs and export raw per-run tables. Invocation from the project root."""
import csv, json, statistics, hashlib, sys
from fair_data import out, tests, main, describe

def read(name):return json.loads((out/(name+'.json')).read_text())
def csv_table(name,rows):
    cols=list(dict.fromkeys(k for row in rows for k in row))
    with open(name,'w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=cols,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def export():
    assert describe()['test_digest']=='38f9e19ab31b79dabbc2a65c138be4caf2df4887de028989372424e5f5f6ff52'
    rules=[r for f in sorted(out.glob("rules_*.json")) for r in json.loads(f.read_text())]
    nets=[json.loads(f.read_text()) for f in sorted(out.glob("net_*.json"))]
    assert len(rules)==252 and len(nets)==24
    assert len({(r['method'],r['split'],r['source']) for r in nets})==24
    for r in rules+nets:
        assert set(r['score'])==set(tests)
        assert all(0<=s<=len(tests[k]) for k,s in r['score'].items())
        assert r['correct']==sum(r['op'])==sum(s for k,s in r['score'].items() if not k.startswith('x'))
        assert r['outside']==sum(s for k,s in r['score'].items() if k.startswith('x'))
    for r in rules:
        assert r['hash']==hashlib.sha256((out/(r['hash']+'.dec')).read_bytes()).hexdigest()
    for r in nets:
        best=max(r['history'],key=lambda t:t['val'])
        assert best['epoch']==r['selected'] and best['test']==r['correct']
    for src in ('teacher','clean'):
        hashes={(r['split'],r['method']):r['hash'] for r in rules if r['source']==src and r['n']==384}
        for a,b in [('original','search_grad'),('fixed_irls','fixed_grad'),('poly_irls','poly_grad')]:
            for i in range(3):assert hashes[i,a]==hashes[i,b]
    budgets=read('budget')
    assert len(budgets)==108
    csv_table("fair_iterations.csv",budgets)
    obs=[]
    histories=[]
    for r in rules+nets:
        neural='history' in r
        row=dict(method=r['method'],split=r['split'],source=r['source'],examples=3*r.get('n',384),
            correct624=r['correct'],long528=r['correct']-r['score']['random3'],outside96=r['outside'],
            plus208=r['op'][0],minus208=r['op'][1],times208=r['op'][2],**r['score'],
            prep_s=round(r['cold'] if neural else r['fit'],7),peak_MiB=r['peak'])
        if neural:
            row.update(prefix_s=round(r['prefix'],6),fit_cached_s=round(r['warm'],6),inference624_s=round(r['eval_s'],6),
                       selected_epoch=r['selected'],epoch300_test=r['history'][-1]['test'],parameters=r['parameters'],
                       stored_bytes=r['bytes'],ok_digits=r['ok_digits'],all_digits=r['all_digits'],fit_process_peak_MiB=r['training_process_peak'])
            for t in r['history']:
                histories.append(dict(method=r['method'],split=r['split'],source=r['source'],epoch=t['epoch'],
                    train1152=t['train'][0],train_digit_acc=t['train'][1],validation288=t['val'][0],val_digit_acc=t['val'][1],
                    elapsed_s=t['elapsed'],test624=t['test'],selected=int(r['selected']==t['epoch'])))
        else:
            row.update(inference720_s=r['eval'],domain280=r['domain'],cells300=r['cells'],stored_bytes=311,
                train_complete=r['train'],sha256=r['hash'],compilable=int(r['compilable']),
                smoothing='/'.join(map(str,r['smooth'])),repeat='/'.join(map(str,r['repeat'])))
        obs.append(row)
    csv_table("fair_scores.csv",obs)
    csv_table("fair_learning.csv",histories)
    evidence={k:read(k) for k in ['design','timing','prefix','plain','tiny','smol','check','four','frozen']}
    assert len(evidence['timing'])==72 and len(evidence['tiny'])==7
    assert all(r['tokens']==r['total'] for r in evidence['check'].values())
    from circuit import Circuit
    for model in evidence['tiny']+evidence['smol']:
        h=model['hash']
        expected=next(r for r in rules if r['hash']==h)['score']
        circuit=Circuit(out/(h+'.dec'))
        invalid={}
        for k in model['scores']:
            failures=0
            for q in tests[k]:
                try:circuit.run(*q)
                except ValueError:failures+=1
            invalid[k]=failures
        model['invalid_reference']=invalid
        model['different_given_valid']={k:len(tests[k])-invalid[k]-n for k,n in model['equal'].items()}
        model['exact_difference']={k:n-expected[k] for k,n in model['scores'].items()}
    evidence['timing_fields']=['repeat','method','split','fit_seconds']
    evidence['prefix_fields']=['seconds','peak_MiB','activation_bytes']
    evidence['timing_unit']='seconds'
    with open('fair_evidence.json','w') as f:json.dump(evidence,f,indent=2)
    print("verified",len(obs),len(histories))
if __name__=='__main__':export()
