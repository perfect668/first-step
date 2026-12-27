"""M5's exact 2 mm projection, each estimator using its own S0 mask."""
import argparse,time
from types import SimpleNamespace
from study8 import *
from score import Rays

COUNT=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')

def project_seq(x,faces,xyz,lib):
    roi=SimpleNamespace(xy=xyz[:,:2],z=xyz[:,2],pitch=.002)
    keep=[]
    for i in range(0,len(x),192):
        c,d=lib.project(x[i:i+192],faces,roi,True)
        mask=np.isfinite(d)
        np.testing.assert_array_equal(c,mask.sum(1))
        keep.append(np.packbits(mask,axis=1))
        del d,mask
    return np.vstack(keep)

def caches(st,method):
    """Only cache immutable GT. A stale prediction must never be reused."""
    rois=load(M/'evidence/regions.npz')
    f=rois['faces']
    np.testing.assert_array_equal(f,load(A/'mesh.npz')['faces'])
    if method=='truth':
        target=folder(st.pool)/'truth_masks'
        target.mkdir(parents=True,exist_ok=True)
        meta=dict(masks=sha(M/'evidence/regions.npz'),q=read(A/'data.json')['sha_xyz'],
                  source=sha(O/'lib/vertical.so'),order=[r['episode'] for r in st.rr])
        ok=target/'index.json'
        if ok.exists():
            checks=read(ok)
            if checks['meta']==meta and all(sha(target/(k+'.npy'))==checks['files'][k] for k in ZONES):
                return {k:np.load(target/(k+'.npy'),mmap_mode='r') for k in ZONES}
    lib=Rays(O/'lib/vertical.so')
    x=st.q if method=='truth' else st.template[None] if method=='mean' else st.shuffled if method=='shuffle' else st.pred
    out={}
    for k in ZONES:
        start=time.perf_counter()
        out[k]=project_seq(x,f,rois[k+'_xyz'],lib)
        print('project',method,k,len(x),round(time.perf_counter()-start,2),flush=True)
        if method=='truth':np.save(target/(k+'.npy'),out[k])
    if method=='truth':
        dump(ok,dict(meta=meta,files={k:sha(target/(k+'.npy')) for k in ZONES}))
    return out

def values(st,r,region,pack,method,truth=None):
    sl=st.ix(r)
    counts=[]
    state={}
    for k in ZONES:
        if method=='mean':m=np.broadcast_to(pack[k][0],(r['n'],pack[k].shape[-1]))
        else:m=pack[k][sl]
        if truth is not None:
            full=truth[k+'_covered']
            np.testing.assert_array_equal(truth[k+'_xyz'],region[k+'_xyz'])
            np.testing.assert_array_equal(np.packbits(full,axis=1),m[(truth['tick']-r['first'])//5])
        base=int(COUNT[m[0]].sum())
        state[k+'_base']=base
        if k=='right_calf':
            total=COUNT[m].sum(1)
            v=total.astype('f8')*100/len(region[k+'_xyz'])
            if truth is not None:
                series=load(O/r['episode']/'coverage.npz')
                ticks=st.data['tick'][indices(r)]
                p=np.searchsorted(series['tick'],ticks)
                np.testing.assert_array_equal(ticks,series['tick'][p])
                np.testing.assert_array_equal(series['count'][p],total)
        else:
            v=COUNT[m[0:1]&~m].sum(1).astype('f8')*100/base if base else np.full(len(m),np.nan)
        counts.append(v)
    return np.stack(counts,axis=1),state

def run(pool,dest=None,check=False):
    st=Study(pool,dest,not check)
    region=load(M/'evidence/regions.npz')
    gt=caches(st,'truth')
    if not check:
        fixed=caches(st,'mean')
        model=caches(st,'rgb')
        # Reuse projection masks only for bit-identical meshes, otherwise
        # reproject the actual shuffled forward pass (e.g. a partial batch).
        if 'shuffle' in st.methods:
            if read(st.p/'shuffle.json')['max_difference_mm']==0:
                shuffled={k:model[k][st.donor] for k in ZONES}
            else:shuffled=caches(st,'shuffle')
    ref,episodes,judgments,base,trace=[],[],[],[],defaultdict(list)
    masks=defaultdict(list)
    for r in st.rr:
        p=O/r['episode']
        truth=load(p/'masks.npz')
        t=truth['tick']
        names=truth['names']
        assert names[0]=='S0' and t[0]==r['first'] and ((t-r['first'])%5==0).all()
        tt=(t-r['first'])//5
        scores=read(p/'scores.json')
        actual,prev=values(st,r,region,gt,'truth',truth)
        for i,key in zip(tt,names):
            for j,k in enumerate(ZONES):
                v=scores[key][k]['exposed' if j else 'fraction']
                assert (v is None and np.isnan(actual[i,j])) or abs(100*v-actual[i,j])<1e-9
        ref.append({**which(r),'frames':r['n'],'checkpoints':len(t),'regions':len(ZONES),
                    'S1':int('S1' in names),'S2':int('S2' in names)})
        if check:continue
        # Keep packed 2 mm mask witnesses for an offline S0/S1/S2 recount.
        ix=tt.astype(int)+st.ix(r).start
        masks['episode'].append(np.full(len(tt),r['idx'],dtype='i'))
        masks['tick'].append(t)
        masks['state'].append(names)
        for mode,v in st.estimates(r):
            if mode!='mean':masks[mode+'_mesh'].append(v[tt])
            data=gt if mode=='truth' else fixed if mode=='mean' else shuffled if mode=='shuffle' else model
            for key in ZONES:
                take=data[key][np.zeros(len(tt),int) if mode=='mean' else ix]
                masks[mode+'_'+key].append(take)
        trace['tick'].append(st.data['tick'][indices(r)])
        trace['episode'].append(np.full(r['n'],r['idx']))
        trace['truth'].append(actual)
        base.append(dict(**fingerprint(r,'truth'),**prev))
        for method in st.methods:
            pred,prev=values(st,r,region,fixed if method=='mean' else shuffled if method=='shuffle' else model,method)
            base.append(dict(**fingerprint(r,method),**prev))
            trace[method].append(pred)
            delta=abs(pred-actual)
            rt=actual[:,1:].max(1)
            rp=pred[:,1:].max(1)
            trace[method+'_errors'].append(np.c_[delta[:,0],abs(rp-rt)])
            for name,vec in [('calf',delta[:,0]),('max_exposure',abs(rp-rt)),*[(k,delta[:,i+1]) for i,k in enumerate(PROTECT)]]:
                finite=np.isfinite(vec)
                episodes.append(dict(**fingerprint(r,method),metric=name,frames=r['n'],
                    undefined=int((~finite).sum()),**stats(vec[finite])))
            for key in ('S0','S1','S2'):
                for j,k in enumerate([*ZONES,'max_exposure']):
                    exists=key in names
                    threshold=(20 if key=='S1' else 90) if not j else 10
                    lower=key!='S1' and not j
                    row=dict(**fingerprint(r,method),state=key,region=k,threshold=threshold,op='ge' if lower else 'le',
                            present=int(exists),n=0,missing=int(not exists),undefined=0,flip=0,
                            false_pass=0,false_fail=0)
                    if exists:
                        i=int(tt[list(names).index(key)])
                        x,y=(rt[i],rp[i]) if j==len(ZONES) else (actual[i,j],pred[i,j])
                        if not np.isfinite(x+y):row.update(undefined=1)
                        else:
                            a,b=(x>=threshold,y>=threshold) if lower else (x<=threshold,y<=threshold)
                            row.update(n=1,tick=int(t[list(names).index(key)]),truth_pct=x,estimate_pct=y,
                                mean=abs(x-y),truth_pass=int(a),estimate_pass=int(b),flip=int(a!=b),
                                false_pass=int(not a and b),false_fail=int(a and not b))
                    judgments.append(row)
    table(st.p/'mask_witness.csv',ref)
    print('COVERAGE_VERIFIED',pool,len(ref),sum(x['frames'] for x in ref),sum(x['checkpoints'] for x in ref),flush=True)
    if check:return
    np.savez_compressed(st.p/'coverage.npz',**{k:np.concatenate(v) for k,v in trace.items()})
    np.savez_compressed(st.p/'checkpoints.npz',**{k:np.concatenate(v) for k,v in masks.items()},
                        counts=np.array([len(region[k+'_xyz']) for k in ZONES]),zones=np.array(ZONES))
    table(st.p/'own_s0.csv',base)
    table(st.p/'coverage_episodes.csv',episodes)
    table(st.p/'coverage.csv',nested(episodes,['method','metric'],['mean','median','p95'],['n','undefined']))
    table(st.p/'threshold_cases.csv',judgments)
    summary=nested(judgments,['method','state','region'],['mean'],['n','present','missing','undefined','flip','false_pass','false_fail'])
    table(st.p/'threshold.csv',summary)
    for x in summary:
        if x['group']=='all' and x['method']=='rgb' and x['region'] in ('right_calf','max_exposure'):
            print(x['state'],x['region'],x['mean'],'flip',x['flip'],'/',x['n'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pool',choices=['demo','validation','comparison'])
    p.add_argument('--dir',type=Path)
    p.add_argument('--check',action='store_true')
    v=p.parse_args()
    run(v.pool,v.dir,v.check)
