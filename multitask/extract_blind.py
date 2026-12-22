"""Extract all opaque slots, recording the strings sent and the hard replies received."""
import json,gzip,sys,subprocess,hashlib,time
from pathlib import Path
import numpy as np
from discover import discover
from packet import pack
def blind(oracle,count):
    tables=[]
    results=[]
    for slot in range(count):
        def ask(batch):
            return oracle(slot,batch)
        table,info=discover(ask)
        tables.append(table)
        results.append(info)
        print(slot,info,flush=True)
    return pack(tables),results

def main():
    if len(sys.argv)>1 and sys.argv[1]=='replay':
        logs=iter(json.loads(gzip.decompress(Path('queries.json.gz').read_bytes())))
        def replay(slot,x):
            i,words,y=next(logs)
            assert i==slot and words==x.tolist()
            return np.array(y)
        data,info=blind(replay,7)
        assert data==Path('skills.mly').read_bytes() and next(logs,None) is None
        print('Replay OK')
        return
    log=[]
    peer=subprocess.Popen([sys.executable,'serve.py'],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    def ask(tag,batch):
        x=batch.tolist()
        peer.stdin.write(json.dumps([tag,x])+'\n')
        peer.stdin.flush()
        y=json.loads(peer.stdout.readline())
        log.append([tag,x,y])
        return np.array(y,dtype=int)
    try:
        packet,info=blind(ask,7)
    finally:
        peer.stdin.close()
        peer.wait()
    Path('skills.mly').write_bytes(packet)
    Path('queries.json.gz').write_bytes(gzip.compress(json.dumps(log,separators=(',',':')).encode(),mtime=0))
    Path('discovery.json').write_text(json.dumps(dict(slots=info,bytes=len(packet),hex=packet.hex(),
         sha256=hashlib.sha256(packet).hexdigest()),indent=1))
    print('packet',len(packet))
if __name__=='__main__':main()
