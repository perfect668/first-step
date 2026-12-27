"""SILR A.1 single-image estimator. Only model inputs at inference: RGB patches.

The DINOv2-S/14 module accepts Meta's original, non-register checkpoint.
No torch.hub execution, external model library or internet access is needed.
"""
import math
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

NV,NP,D=1891,784,256
CENTER=(0.,0.,2.)
SCALE=.1
SEED_B=2026122708
DINO_SHA='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'

def normal(rgb):
    x=rgb.permute(0,3,1,2).float()*(1/255.)
    return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]

def pack_target(bed,T):
    T=np.asarray(T)
    return ((np.asarray(bed)@T[:3,:3].T+T[:3,3]-CENTER)/SCALE).astype('f4')

def camera_units(y):
    return y.float()*SCALE+y.new_tensor(CENTER,dtype=torch.float32)

def to_bed(y,T_bed_optical):
    p=camera_units(y)
    return p@T_bed_optical[:3,:3].T+T_bed_optical[:3,3]

def patches(x,h=6):
    b,n,_=x.shape
    return x.reshape(b,n,3,h,-1).permute(2,0,3,1,4).unbind(0)

class DAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv=nn.Linear(384,1152)
        self.proj=nn.Linear(384,384)
    def forward(self,x):
        q,k,v=patches(self.qkv(x))
        return self.proj(F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(x.shape))

class Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma=nn.Parameter(torch.ones(384))
    def forward(self,x):return self.gamma*x

class Feed(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1=nn.Linear(384,1536)
        self.fc2=nn.Linear(1536,384)
    def forward(self,x):return self.fc2(F.gelu(self.fc1(x)))

class VisionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1=nn.LayerNorm(384,eps=1.e-6)
        self.norm2=nn.LayerNorm(384,eps=1.e-6)
        self.attn=DAttention()
        self.mlp=Feed()
        self.ls1=Scale()
        self.ls2=Scale()
    def forward(self,x):
        x=x+self.ls1(self.attn(self.norm1(x)))
        return x+self.ls2(self.mlp(self.norm2(x)))

class Dino(nn.Module):
    def __init__(self,path):
        super().__init__()
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=DINO_SHA:
            raise ValueError('Expected the official non-register DINOv2 ViT-S/14 weights')
        self.cls_token=nn.Parameter(torch.zeros(1,1,384))
        self.mask_token=nn.Parameter(torch.zeros(1,384))
        self.pos_embed=nn.Parameter(torch.zeros(1,1370,384))
        self.patch_embed=nn.Module()
        self.patch_embed.proj=nn.Conv2d(3,384,14,14)
        self.blocks=nn.Sequential(*(VisionBlock() for _ in range(12)))
        self.norm=nn.LayerNorm(384,eps=1e-6)
        self.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        self.requires_grad_(False)
        self.eval()

    def position392(self):
        # Interpolate on the execution device, as in the official forward.
        # Even 1e-7 CPU/GPU differences can change bfloat16 rounding later.
        grid=self.pos_embed[:,1:].reshape(1,37,37,384).permute(0,3,1,2)
        grid=F.interpolate(grid,scale_factor=(28.1/37,)*2,mode='bicubic',align_corners=False,antialias=False)
        return torch.cat([self.pos_embed[:,:1],grid.flatten(2).transpose(1,2)],1)

    @torch.no_grad()
    def forward(self,x):
        if x.shape[1:]!=(3,392,392):raise ValueError(tuple(x.shape))
        a=self.patch_embed.proj(x).flatten(2).transpose(1,2)
        a=torch.cat([self.cls_token.expand(len(a),-1,-1),a],dim=1)
        return self.norm(self.blocks(a+self.position392()))[:,1:]

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1=nn.LayerNorm(D)
        self.n2=nn.LayerNorm(D)
        self.qkv=nn.Linear(D,3*D)
        self.out=nn.Sequential(nn.Linear(D,D),nn.Dropout(.1))
        self.ff=nn.Sequential(nn.Linear(D,4*D),nn.GELU(),nn.Dropout(.1),nn.Linear(4*D,D),nn.Dropout(.1))
    def forward(self,x,bias=None):
        q,k,v=patches(self.qkv(self.n1(x)),8)
        a=F.scaled_dot_product_attention(q,k,v,attn_mask=bias,dropout_p=.1 if self.training else 0.)
        x=x+self.out(a.transpose(1,2).reshape(x.shape))
        return x+self.ff(self.n2(x))

class Cloth(nn.Module):
    def __init__(self,rest=None):
        super().__init__()
        xyz=np.zeros((NV,3)) if rest is None else np.asarray(rest)
        assert xyz.shape==(NV,3)
        B=np.random.default_rng(SEED_B).normal(0,4.,size=(3,128))
        phi=2*math.pi*xyz@B
        self.register_buffer('B',torch.tensor(B,dtype=torch.float64))
        self.material=nn.Parameter(torch.tensor(np.c_[np.sin(phi),np.cos(phi)],dtype=torch.float32))
        self.proj=nn.Linear(384,D)
        self.fusion=nn.ModuleList(Block() for _ in range(4))
        self.head=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,512),nn.GELU(),
            nn.Linear(512,512),nn.GELU(),nn.Linear(512,3))

    def forward(self,x,invalid=None):
        if x.shape[1:]!=(NP,384):raise ValueError(tuple(x.shape))
        h=self.proj(x)
        h=torch.cat([self.material[None].expand(len(x),-1,-1),h],dim=1)
        bias=None
        if invalid is not None:
            # Padded stride for the fused SDPA kernel. Invalid patches never
            # contribute keys or values in any layer. No material query is masked.
            dt=torch.get_autocast_dtype(h.device.type) if torch.is_autocast_enabled(h.device.type) else h.dtype
            bias=torch.zeros((len(x),1,1,((NV+NP+7)//8)*8),device=h.device,dtype=dt)
            bias=bias[...,:NV+NP]
            bias[...,NV:].masked_fill_(invalid[:,None,None,:],-torch.inf)
        for layer in self.fusion:h=layer(h,bias)
        return self.head(h[:,:NV]).float()
