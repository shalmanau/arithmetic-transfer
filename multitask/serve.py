"""The isolated peer. Its only output is a matrix of greedy class decisions."""
import sys,json,torch
import numpy as np
from donor import load,replies
torch.set_num_threads(2)
net=load('teacher.pt')
for line in sys.stdin:
    tag,words=json.loads(line)
    y=replies(net,tag,np.asarray(words))
    print(json.dumps(y.tolist(),separators=(',',':')),flush=True)
