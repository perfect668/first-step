"""Coverage and stretch costs with the same masks as the M5 evaluator."""
from pathlib import Path
import os
import numpy as np
from score import PROTECTED, Rays, regions

TERMS = ('target','exposure','action','drift','stretch')


def incident(mesh,ids):
    # One-ring patch. All three edges of any face touching a bound vertex.
    tri = mesh['faces']
    tri = tri[np.isin(tri,ids).any(1)]
    ab = np.unique(np.sort(np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),1),axis=0)
    p = mesh['rest'].astype(float)
    return ab, np.linalg.norm(p[ab[:,0]]-p[ab[:,1]],axis=1)


def local_strain(q,patch):
    edges,rest = patch
    return np.linalg.norm(q[...,edges[:,0],:].astype(float)-q[...,edges[:,1],:],axis=-1)/rest


class Metrics:
    def __init__(self,cfg,mesh,q0):
        self.rays = Rays(Path(os.environ['M5_LIB'])/'vertical.so')
        self.f = mesh['faces']
        self.rois = regions(cfg)
        self.total = len(self.rois['right_calf'].xy)
        assert self.total==9400
        self.base = {k:np.isfinite(self.rays.project(q0[None],self.f,self.rois[k],True)[1][0])
                     for k in PROTECTED}
        self.denom = np.array([self.base[k].sum() for k in PROTECTED])

    def count(self,q):
        return self.rays.project(q,self.f,self.rois['right_calf'])[0]

    def lost(self,q):
        out = np.empty((len(q),len(PROTECTED)),np.int32)
        for i,k in enumerate(PROTECTED):
            _,gap = self.rays.project(q,self.f,self.rois[k],True)
            out[:,i] = np.sum(self.base[k]&~np.isfinite(gap),axis=1)
        return out


def contributions(records,cfg,denom,lift):
    # Layout [lane, horizon, component]. Scores are computed only for completed samples.
    loss = records['lost']/np.where(denom>0,denom,np.inf)
    cov = records['covered']/9400.
    target = cov if lift else 1.-cov
    stretch = np.maximum(0.,records['peak']-cfg['stretch_knee'])/cfg['stretch_scale']
    eps = records['applied']/cfg['scale_m']
    drift = records['drift']/cfg['drift_scale_m']
    terms = np.stack([target,loss.max(-1),np.mean(eps**2,axis=-1),
                      np.sum(drift**2,axis=-1),stretch**2],axis=-1)
    stage = np.asarray(cfg['discount'],float)
    terms *= np.array([cfg['weight'][k] for k in TERMS])
    terms *= (stage/stage.sum())[None,:,None]
    terms[~records['ok']] = np.nan
    cost = terms.sum(axis=(1,2))
    cost[records['error']!=0] = np.nan
    return terms,cost


def combine(cost,adjustments,cfg):
    # The zero-noise path is never part of this set. One normalization across all batches.
    weights = np.zeros(len(cost))
    idx = np.isfinite(cost)
    if not idx.any():
        return weights, np.zeros_like(adjustments[0]), 'no_valid'
    score = cost[idx]
    x = np.exp(-(score-score.min())/cfg['temperature'])
    weights[idx] = x/x.sum()
    mixed = np.einsum('k,kht->ht',weights,adjustments)
    if np.ptp(score)<=cfg['tie']:
        return weights,mixed,'no_contrast'
    return weights,mixed,''
