"""Network interface only. No imports of task definitions. Four possible replies per position."""
import torch
from torch import nn
import numpy as np

class Teacher(nn.Module):
    def __init__(self,num,dim=112):
        super().__init__()
        self.embed=nn.Embedding(num*4,48)
        self.rnn=nn.GRU(48,dim,batch_first=True)
        self.out=nn.Linear(dim,4)
    def forward(self,x):
        return self.out(self.rnn(self.embed(x))[0])
def load(path):
    state=torch.load(path,weights_only=True,map_location='cpu')
    model=Teacher(state['embed.weight'].shape[0]//4,state['out.weight'].shape[1])
    model.load_state_dict(state)
    return model.eval()
@torch.no_grad()
def replies(net,tag,x):
    inp=torch.as_tensor(x,dtype=torch.long)+tag*4
    return torch.cat([net(piece).argmax(-1) for piece in inp.split(512)]).numpy()
