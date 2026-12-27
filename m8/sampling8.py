"""Sampling is metadata-only. Images are not augmented or shuffled at evaluation."""
import numpy as np
from common8 import *
from input8 import project

MASS=dict(approach=.09,uncover=.29,settle1=.14,regrasp=.17,cover=.24,settle2=.07)

def make():
    meta=read(A/'data.json')
    n=meta['split']['train']['frames']
    rec=read(R/'episodes.json')
    a=load(R/'dataset.npz')
    use=a['unique'][:n]
    assert use.sum()==meta['split']['train']['unique_states']
    q=np.load(R/'truth.npy','r')[:n]
    phase=a['phase'][:n]
    stage=a['period'][:n]
    scene=np.array([r['scene'] for r in rec])[a['ei'][:n]]
    assert len(set(scene))==48 and set(stage)==set(MASS)
    motion=np.zeros(n)
    for r in rec:
        if r['pool']!='train': continue
        sl=indices(r)
        changes=np.linalg.norm(np.diff(q[sl],axis=0),axis=-1)*1000.
        if len(changes):
            motion[sl][1:]=np.quantile(changes,.95,axis=1)
    w=np.zeros(n)
    for part,mass in MASS.items():
        pick=use&(stage==part)
        for key in sorted(set(scene[pick])):
            same=np.flatnonzero(pick&(scene==key))
            # Balance phases inside a period without overweighting a single tick.
            _,inv,cnt=np.unique(phase[same],return_inverse=True,return_counts=True)
            coeff=(.2+np.minimum(1.,motion[same]/2.0))/np.sqrt(cnt[inv])
            # Cap the influence of short / stationary episodes (including timeouts).
            w[same]=coeff/coeff.sum()*min(1.,(len(same)/96)**.82)
        w[pick]*=mass/w[pick].sum()
    assert np.isclose(w.sum(),1.) and np.array_equal(w>0,use)
    cfg=read(R/'calibration.json')
    pos=a['tip'][:n,:3,3].copy()
    bound=(a['count'][:n]>0)
    ind=np.flatnonzero(bound)
    ids=a['ids'][ind]
    assert (ids[:,0]>=0).all()
    # Handle edge endpoints in either order, and single-vertex captures.
    for k in [1,2]:
        ix=np.flatnonzero(a['count'][:n]==k)
        pos[ix]=q[ix[:,None],a['ids'][ix,:k]].mean(1)
    centre,_=project(pos,cfg['K392'],np.linalg.inv(cfg['T_bed_optical']))
    centre=np.rint(centre).astype('i')
    summary=[]
    for key in sorted(set(scene)):
        for part in MASS:
            pick=(scene==key)&(stage==part)
            if pick.any():
                summary.append(dict(scene=key,period=part,raw=pick.sum(),unique=use[pick].sum(),
                     active_grasp=int(bound[pick&use].sum()),slow=int((motion[pick&use]<.25).sum()),
                     draw_mass=w[pick].sum()))
    table(A/'sampling.csv',summary)
    # The constant mean baseline averages the deduplicated training states,
    # without access to the test set or any phase at inference.
    total=np.zeros((1891,3),np.float64)
    for i in range(0,n,256):
        total+=q[i:i+256][use[i:i+256]].sum(0,dtype=np.float64)
    np.save(A/'mean_bed.npy',(total/use.sum()).astype('f'))
    prob=R/'train_weights.npz'
    np.savez(prob,w=w,centre=centre,active=bound,velocity95_mm=motion)
    print(len(scene),use.sum(),'mass',dict(zip(MASS,[round(w[stage==p].sum(),4) for p in MASS])),flush=True)

def order(w,epoch,batch=32):
    # Systematic resampling, rotated stratum offset across epochs.
    n=int(np.ceil(np.count_nonzero(w)/batch))*batch
    cdf=w.cumsum()
    cdf[-1]=1
    u=(np.arange(n)+(.371+(epoch+1)*.618033988749895)%1)/n
    ix=np.searchsorted(cdf,u,side='right')
    np.random.default_rng([SEED,epoch]).shuffle(ix)
    assert len(ix)==n and (w[ix]>0).all()
    return ix

if __name__=='__main__':
    make()
    w=load(R/'train_weights.npz')['w']
    total=np.zeros(len(w),dtype='i')
    per=[]
    for i in range(50):
        ix=order(w,i)
        total+=np.bincount(ix,minlength=len(w)).astype('i')
        per.append(dict(epoch=i+1,draws=len(ix),different=len(set(ix)),hash=digest(ix)))
    dump(A/'draws.json',dict(covered=int((total>0).sum()),unique=int((w>0).sum()),epochs=per,
         min_draws=int(total[w>0].min()),max_draws=int(total.max()),steps_total=int(total.sum()/32)))
    print('covered',int((total>0).sum()),'max draws',int(total.max()),'min',int(total[w>0].min()))
