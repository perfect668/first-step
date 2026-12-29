"""Scoring-side reduction of saved predictions. No influence on sensor processing.
Re-read and checksum all mesh blocks; all comparisons use the same frame and edge.
"""
import argparse,os,time
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor,as_completed
from types import SimpleNamespace
import numpy as np
from common9 import Z,R,O,M,PROTECT,load,nominal,read,rows,sha,table,dump,digest
from offline93 import output,key,blocks,MODES
from condition9 import crossings
from queue9 import lock,atomic
from score import Rays
from bench93 import edge_pair
VIEWS=('visible_both','top_only','head_only','neither')
REGIONS=('surface','near','foot','target60','actual60')
COV=('right_calf',*PROTECT,'face')
FEATURES=('midpoint','tangent','normal','approach','height','angle','endpoints')
@lru_cache(1)
def index():
    ref=np.load(R/'truth.npy','r')
    with np.load(R/'dataset.npz') as a:data={k:a[k] for k in ('ei','phase','period','unique','tick','tip')}
    _,m=nominal()
    f=m['faces'].astype('i4')
    edges=np.unique(np.sort(np.vstack((f[:,:2],f[:,1:],f[:,::2])),axis=1),axis=0)
    rest=m['rest'].astype('d')
    lengths=np.linalg.norm(rest[edges[:,1]]-rest[edges[:,0]],axis=1)
    roi=load(M/'evidence/regions.npz')
    assert np.array_equal(f,roi['faces'])
    rois={k:SimpleNamespace(xy=roi[k+'_xyz'][:,:2],z=roi[k+'_xyz'][:,2],pitch=.002) for k in COV}
    rays=Rays(Path(os.environ['M5_LIB'])/'vertical.so')
    return data,ref,rest,f,edges,lengths,rois,rays

def select(events,name):
    return [x for x in events if x['event']==name]

def roster(r,tags,states):
    p=O/r['episode']
    events=read(p/'events.json')
    rest=index()[2]
    ticks=tags['tick']
    n=r['n']
    grasp=np.where(ticks>=states['S1']['tick'],2,1) if 'S1' in states else np.ones(n,int)
    edges=np.full((n,2),-1,'i4')
    sections=np.full(n,'sequence',dtype='<U10')
    target,actual=np.zeros((2,n,len(rest)),bool)
    ref_T=np.zeros((n,4,4),'d')
    close_t=np.full(n,-1,int)
    targets=[]
    for g,event in enumerate(('scan','rescan'),1):
        idx=grasp==g
        rec=select(events,event)
        item=rec[0]['selected'] if rec else None
        if item is not None:
            a=item if isinstance(item,int) else item['i']
            ids=edge_pair(a,g)
            edges[idx]=ids
            target[idx]=np.linalg.norm(rest-rest[ids].mean(0),axis=1)<=.0600001
            sections[ticks==rec[0]['tick']]='scan'
        closes=select(events,'close')
        if len(closes)<g:continue
        c=closes[g-1]
        assert item is not None
        t=c['tick']
        close_t[idx]=t
        ref_T[idx]=np.asarray(c['T'])
        sections[ticks==t]='close'
        sections[ticks==t-(10 if g==1 else 5)]='track'
        if c['ids']:
            actual[idx]=np.linalg.norm(rest-rest[c['ids']].mean(0),axis=1)<=.0600001
        targets.append(dict(grasp=g,edge=ids.tolist(),tick=t,actual=c['ids'],actual_method=c['method']))
    visible=(tags['tag']==0)
    vis=np.full(n,-1,'i1')
    mask=edges[:,0]>=0
    jj=np.arange(n)[mask]
    if len(jj):
        joint=np.take_along_axis(visible[jj],edges[jj,None,:],2)
        top,head=joint.all(2).T
        vis[jj]=3-2*top.astype(int)-head.astype(int)
    return dict(grasp=grasp,edge=edges,section=sections,target=target,actual=actual,close_T=ref_T,
                close_t=close_t,targets=targets,visibility=vis)

def calc_area(pts,f):
    a,b,c=[pts[:,f[:,i]] for i in range(3)]
    return np.cross(b-a,c-a)

def surface(a,gt,roster,tags,i):
    # n x mode x version x V x 3. All reported distances in mm.
    n=len(a)
    delta=(a.astype('d')-gt[:,None,None])*1000.
    d=np.sqrt(np.einsum('...i,...i->...',delta,delta))
    ix=np.arange(1891)
    k=slice(i,i+n)
    mask=[np.ones((n,len(ix)),bool),np.tile(ix%31==0,(n,1)),np.tile(ix>=1860,(n,1)),
        roster['target'][k],roster['actual'][k]]
    top,head=(tags['tag'][k]==0).transpose(1,0,2)
    vis=[mask[0],top&head,top&~head,~top&head,~top&~head]
    groups=(np.stack(mask,axis=1)[:,:,None]&np.stack(vis,axis=1)[:,None])
    sizes=groups.sum(-1)
    assert np.all(sizes[:,:,1:].sum(2)==sizes[:,:,0])
    sums=np.einsum('nabi,nrvi->nabrv',d,groups,dtype=np.float64)
    av=np.divide(sums,sizes[:,None,None],out=np.full_like(sums,np.nan),where=sizes[:,None,None]>0)
    ids=roster['edge'][k]
    val=ids[:,0]>=0
    j=np.arange(n)
    A=gt[j,ids[:,0]].astype('d')
    B=gt[j,ids[:,1]].astype('d')
    e=delta[j,:,:,ids[:,0]]
    h=delta[j,:,:,ids[:,1]]
    mid=.5*(e+h)
    edge=(B-A)[:,None,None,:]
    changed=edge+(h-e)*.001
    length=np.linalg.norm(mid,axis=-1)
    endpoints=.5*(np.linalg.norm(e,axis=-1)+np.linalg.norm(h,axis=-1))
    cross=np.linalg.norm(np.cross(edge,changed),axis=-1)
    angle=np.degrees(np.arctan2(cross,(edge*changed).sum(-1)))
    def frame(T,ok):
        rot=np.einsum('nabi,nij->nabj',mid,T[:,:3,:3])
        output=np.stack([length,rot[...,0],rot[...,1],rot[...,2],mid[...,2],angle,endpoints],-1)
        output[~ok]=np.nan
        return output.astype('f')
    inst=frame(roster['tip'][k],val)
    closure=frame(roster['close_T'][k],val&(roster['close_t'][k]>0))
    return dict(means=av.astype('f'),sizes=sizes.astype('i4'),err=inst,err_close=closure)

def validity(q,gt,diag,i):
    data,ref,rest,f,ij,norms,*_=index()
    n=len(q)
    old=calc_area(q[:,0,0],f)
    gt_area=calc_area(gt,f)
    values=[]
    for m,variants in enumerate(q.transpose(1,2,0,3,4)):
        pair=[]
        for variant,p in enumerate(variants):
            scale=np.linalg.norm(p[:,ij[:,0]]-p[:,ij[:,1]],axis=-1)/norms
            norm=calc_area(p,f)
            base_flip=((norm*old).sum(-1)<0.).sum(-1)
            orientation=((norm*gt_area).sum(-1)<0.).sum(-1)
            crosses=[crossings(x) for x in p]
            if variant:np.testing.assert_array_equal(crosses,diag['crossed'][i:i+n,m])
            pair.append(np.stack([scale.min(1),scale.max(1),np.mean(abs(scale-1.),1),
                          ((scale>1.5)|(scale<.5)).sum(1),base_flip,orientation,crosses],-1))
        values.append(np.stack(pair,1))
    result=np.stack(values,1)
    assert (result[:,:,0,-1]<=result[:,0:1,0,-1]).all()
    assert not result[:,:,0,-3].any()
    return result.astype('f')

def coverage(r,selected,states):
    v,ref,_,f,_,_,rois,rays=index()
    p=O/r['episode']
    ref_scores=read(p/'scores.json')
    record=load(p/'masks.npz')
    arr=[]
    for stage,s in states.items():
        trial=selected[s['tick']]
        idx=r['start']+(s['tick']-r['first'])//5
        arr.append(np.concatenate([ref[idx][None],trial.reshape(-1,1891,3)]))
    arr=np.stack(arr)
    keys=list(states)
    out=[]
    for name,region in rois.items():
        count,gaps=rays.project(arr.reshape(-1,1891,3),f,region,True)
        mask=np.isfinite(gaps).reshape(len(keys),9,-1)
        assert np.array_equal(count,mask.sum(2).ravel())
        np.testing.assert_array_equal(mask[:,0],record[name+'_covered'])
        baseline=mask[0].sum(1)
        lost=(mask[0,None]&~mask).sum(2)
        fraction=mask.mean(2)
        loss=np.divide(lost,baseline[None],out=np.full(fraction.shape,np.nan),where=baseline[None]>0)
        for k,stage in enumerate(keys):
            assert abs(fraction[k,0]-ref_scores[stage][name]['fraction'])<1.e-10
            truth_loss=ref_scores[stage][name]['exposed']
            if truth_loss is not None:assert abs(loss[k,0]-truth_loss)<1.e-10
            for m,mode in enumerate(MODES):
                for j,label in enumerate(('fused','used')):
                    ix=1+2*m+j
                    actual,est=mask[k,0],mask[k,ix]
                    gap=100.*float(fraction[k,ix]-fraction[k,0])
                    miss=100.*float(loss[k,ix]-loss[k,0]) if baseline[0] and baseline[ix] else None
                    out.append(dict(idx=r['idx'],scene=r['scene'],pool=r['pool'],episode=r['episode'],stage=stage,
                        tick=states[stage]['tick'],zone=name,mode=mode,version=label,n=len(actual),
                        actual_percent=fraction[k,0]*100.,estimate_percent=fraction[k,ix]*100.,
                        error_pp=gap,abs_pp=abs(gap),disagreement_pp=np.mean(actual!=est)*100.,
                        lost_actual_pp=None if truth_loss is None else 100.*truth_loss,
                        lost_est_pp=100.*loss[k,ix] if baseline[ix] else None,lost_error_pp=miss,
                        lost_abs_pp=abs(miss) if miss is not None else None))
    return out

def one(r):
    src=output(r)
    p=Z/'reduced'/r['pool']/key(r)
    if r['pool']=='comparison':assert (Z/'freeze.json').exists()
    start=time.monotonic()
    p.mkdir(parents=True,exist_ok=True)
    with lock(p/'reduce.lock'):
        done=p/'complete.json'
        if done.exists():
            c=read(done)
            assert sha(__file__)==c['source'] and sha(src/'complete.json')==c['input']
            assert c['errors']==sha(p/'errors.npz') and c['coverage']==sha(p/'coverage.csv')
            return r['idx'],r['n'],'cached'
        inv=rows(Z/'inventory.csv')[r['idx']]
        d,truth,*_=index()
        sl=slice(r['start'],r['start']+r['n'])
        path=R/'visibility'/(key(r)+'.npz')
        assert inv['visibility_sha']==sha(path)
        assert inv['events_sha']==sha(O/r['episode']/'events.json')
        assert sha(src/'diagnostic.npz')==read(src/'complete.json')['info']
        tags=load(path)
        diag=load(src/'diagnostic.npz')
        ticks=d['tick'][sl]
        assert (d['ei'][sl]==r['idx']).all()
        np.testing.assert_array_equal(tags['tick'],ticks)
        np.testing.assert_array_equal(diag['tick'],ticks)
        states=read(O/r['episode']/'states.json')
        which={x['tick'] for x in states.values()}
        rr=roster(r,tags,states)
        rr['tip']=d['tip'][sl]
        scores=[]
        selected={}
        for i,q in blocks(r):
            gt=truth[sl][i:i+len(q)]
            row=surface(q,gt,rr,tags,i)
            row.update(validity=validity(q,gt,diag,i))
            scores.append(row)
            for j,t in enumerate(ticks[i:i+len(q)]):
                if t in which:selected[int(t)]=q[j].copy()
        metrics={k:np.concatenate([z[k] for z in scores]) for k in scores[0]}
        assert len(metrics['means'])==r['n']
        fields={k:rr[k] for k in ['grasp','edge','section','visibility','close_t']}
        np.savez_compressed(p/'errors.npz',**metrics,**fields,**{k:d[k][sl] for k in ['tick','phase','period','unique']})
        table(p/'coverage.csv',coverage(r,selected,states))
        rec=dict(pool=r['pool'],idx=r['idx'],frames=r['n'],scene=r['scene'],episode=r['episode'],targets=rr['targets'],
            source=sha(__file__),input=sha(src/'complete.json'),errors=sha(p/'errors.npz'),coverage=sha(p/'coverage.csv'),
            seconds=time.monotonic()-start)
        atomic(done,rec)
        return r['idx'],r['n'],round(rec['seconds'],2)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('pool',nargs='+',choices=['train','validation','comparison'])
    p.add_argument('--ready',action='store_true')
    p.add_argument('--only',type=int,nargs='+')
    p.add_argument('-j',type=int,default=3)
    a=p.parse_args()
    jobs=[r for r in read(R/'episodes.json') if r['pool'] in a.pool and (not a.only or r['idx'] in a.only)]
    if a.ready:jobs=[r for r in jobs if (output(r)/'complete.json').exists()]
    print('posthoc',len(jobs),'episodes',flush=True)
    with ProcessPoolExecutor(a.j) as pool:
        for x in pool.map(one,jobs):print(*x,flush=True)
if __name__=='__main__':main()
