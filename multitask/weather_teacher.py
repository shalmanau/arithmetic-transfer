"""An out-of-protocol second neural teacher. No transition rules. Train on observed next-day rain."""
import csv,hashlib,io,json,sys,urllib.request
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
URL='https://raw.githubusercontent.com/vega/vega-datasets/main/data/seattle-weather.csv'
SHA='0845078a290b48e3149ab8639966824110a251db4e06fc144c06ebb534af23be'
def data():
    file=Path('seattle-weather.csv')
    raw=file.read_bytes() if file.exists() else urllib.request.urlopen(URL,timeout=60).read()
    assert hashlib.sha256(raw).hexdigest()==SHA
    if not file.exists(): file.write_bytes(raw)
    rows=list(csv.DictReader(io.StringIO(raw.decode())))
    boundary=next(i for i,t in enumerate(rows) if t['date']=='2015-01-01')
    values=np.asarray([[float(t['temp_max'])-float(t['temp_min']),float(t['wind'])] for t in rows])
    cuts=np.median(values[:boundary-1],axis=0)
    codes=(values>cuts).astype(int)@np.array([2,1])
    y=(np.asarray([float(t['precipitation']) for t in rows])>0).astype(int)
    return codes,y,boundary,cuts
class Forecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Conv1d(4,16,2)
        self.out=nn.Linear(16,2)
    def forward(self,x):
        a=F.one_hot(x,4).float().transpose(1,2)
        return self.out(torch.relu(self.conv(F.pad(a,(1,0))).transpose(1,2)))
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.manual_seed(53311)
    model=Forecast()
    if sys.argv[1]=='train':
        codes,y,cut,med=data()
        x=torch.tensor(codes[:cut-1]).unsqueeze(0)
        labels=torch.tensor(y[1:cut])
        opt=torch.optim.AdamW(model.parameters(),lr=.025)
        for step in range(160):
            opt.zero_grad()
            loss=F.cross_entropy(model(x)[0],labels)
            loss.backward()
            opt.step()
        print('training targets',len(labels),'thresholds',med.tolist())
        torch.save(model.state_dict(),'weather.pt')
    elif sys.argv[1]=='serve':
        model.load_state_dict(torch.load('weather.pt',weights_only=True))
        model.eval()
        with torch.no_grad():
            for line in sys.stdin:
                x=json.loads(line)
                print(json.dumps(model(torch.tensor(x)).argmax(-1).tolist()),flush=True)
