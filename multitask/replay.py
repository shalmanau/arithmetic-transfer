"""Reproduce the core extraction offline with NumPy, without Torch, test labels or any models."""
from pathlib import Path
import base64,gzip,hashlib,json
import numpy as np
from extract_blind import blind
from packet import unpack,pack

def main():
    raw=gzip.decompress(base64.b64decode(Path('queries.b64').read_bytes()))
    logs=iter(json.loads(raw))
    def ask(tag,batch):
        k,x,y=next(logs)
        assert k==tag and x==batch.tolist()
        return np.array(y)
    buf,stats=blind(ask,7)
    assert next(logs,None) is None
    d=json.loads(Path('discovery.json').read_text())
    assert d['slots']==stats and d['hex']==buf.hex() and d['sha256']==hashlib.sha256(buf).hexdigest()
    weather=json.loads(Path('weather.json').read_text())
    combined=pack(unpack(buf)[0]+[weather['table']])
    assert combined.hex()==weather['hex']
    print('GRU replay OK. Bytes',len(buf),'SHA-256',d['sha256'])
    print('Combined with saved weather table. Bytes',len(combined))
if __name__=='__main__':main()
