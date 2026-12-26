"""The exact causal input and portable float32 MLP used by both B and C."""
import numpy as np
from common7 import STAGES,LENGTHS,load,sha,read,BASE

# 8 by 8 material grid, extra columns near the accessible hem and calf,
# extra rows in x near the target and the free foot end.
IDS = np.array([31*i+j for i in (0,11,24,35,42,48,55,60)
               for j in (0,1,4,9,12,16,23,30)],np.int64)
XYZ = len(IDS)*3
TARGET = read(BASE/'m4/config.json')['target']
TASK = np.array([TARGET['part'],TARGET['from_x'],TARGET['to_x']])
SCALE_MM = 10.


def observe(q,tip,gap,phase,cursor,anchor):
    # anchor = measured tool position on first entering this held sweep.
    i = STAGES.index(phase)
    assert 0<=cursor<LENGTHS[i]
    u = cursor/LENGTHS[i]
    stage = np.zeros(6)
    stage[i] = 1.
    return np.concatenate([q[IDS].reshape(-1),tip[:3,3],tip[:3,:2].reshape(-1),
          [gap],TASK,anchor,stage,stage*u,stage*u*u,stage*u*(1.-u)]).astype(np.float32)


def normalization(x,blind,point_scale):
    mean = x.mean(0,dtype=float).astype('f')
    sd = x.std(0,dtype=float).astype('f')
    floor = np.full(len(mean),.05,dtype='f')
    floor[:XYZ] = .03
    gain = np.ones(len(mean),dtype='f')
    gain[:XYZ] = 0. if blind else point_scale
    gain[XYZ:XYZ+3] = 1.25
    gain[XYZ+3:XYZ+9] = .25
    gain[XYZ+13:XYZ+16] = .7
    if blind:
        mean[:XYZ] = 0.
        sd[:XYZ] = 1.
    return dict(mean=mean,sd=sd,floor=floor,gain=gain)


def normalize(x,w):
    return (x-w['mean'])/np.maximum(w['sd'],w['floor'])*w['gain']


def forward(x,w):
    z = normalize(x,w)
    for i in range(4):
        z = z@w[f'w{i}']+w[f'b{i}']
        if i!=3:
            z = z/(1.+np.exp(-np.clip(z,-70.,70.)))
    return z.astype(float)*(SCALE_MM*.001)


class Policy:
    def __init__(self,path):
        self.path = path
        self.sha = sha(path)
        self.w = load(path)
        np.testing.assert_array_equal(IDS,self.w['ids'])
        self.blind = bool(self.w['blind'])
        assert self.w['w0'].shape[0]==XYZ+40
        assert [self.w[f'b{i}'].size for i in range(4)]==[512,256,128,3]

    def __call__(self,x):
        return forward(x,self.w)
