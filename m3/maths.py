"""MPPI scoring and weighting in SI units, independent of the simulator."""
import numpy as np

TERMS=("ab","table","limit","action","height","terminal")


def bounded(a,cap):
    return a*np.minimum(1., cap/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-12))


def score(ab,tip,action,zref,cfg):
    # ab = [K,H,2,3], tip and action = [K,H,3]. All terms use post-action states.
    separation=np.linalg.norm(ab[:,:,0,:2]-ab[:,:,1,:2],axis=2)
    down=np.maximum(cfg["table_margin_m"]-tip[:,:,2],0.)
    lo=np.array(cfg["workspace_min_m"])+cfg["inset_m"]
    hi=np.array(cfg["workspace_max_m"])-cfg["inset_m"]
    excess=np.maximum(lo-tip,0.)+np.maximum(tip-hi,0.)
    terminal=np.zeros_like(separation)
    terminal[:,-1]=separation[:,-1]
    terms=np.stack([separation,down**2,(excess**2).sum(2),(action**2).sum(2),
                    (tip[:,:,2]-zref)**2,terminal],axis=2)
    return terms*np.array([cfg["cost"][k] for k in TERMS])


def mix(terms, moves, temp, invalid):
    costs=terms.sum(axis=(1,2))
    costs[invalid]=np.inf
    if invalid.all() or not np.isfinite(costs[~invalid]).all():
        raise ValueError("nonfinite rollout costs")
    w=np.exp(-(costs-costs.min())/temp)
    w/=np.sum(w)
    return costs,w,np.einsum("k,khd->hd",w,moves)
