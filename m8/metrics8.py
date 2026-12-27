"""Material correspondence, dual-camera rescue and per-scene error statistics."""
from study8 import *
import time,argparse

def rectangles(st,r):
    # Material groups are from the canonical mesh; no nearest-neighbour matching.
    mesh=load(A/'mesh.npz')
    n=r['n']
    ledger=neighborhoods(r)
    tags=load(R/'visibility'/f"{r['idx']:03d}.npz")
    np.testing.assert_array_equal(tags['tick'],st.data['tick'][indices(r)])
    t=tags['tag']
    assert t.shape==(r['n'],2,1891)
    idx=np.arange(1891)
    v=t[:,0]==0
    h=t[:,1]==0
    parts=dict(all=np.ones(1891,bool),policy64=np.isin(idx,IDS),near=np.isin(idx,mesh['near']),
               foot=np.isin(idx,mesh['foot']),far=np.isin(idx,mesh['far']),head=np.isin(idx,mesh['head']),
               border=np.isin(idx,np.concatenate([mesh[k] for k in ['near','foot','far','head']])),
               grasp1=ledger[0]['near'],grasp2=ledger[1]['near'])
    stages=st.data['period'][indices(r)]
    periods={'all':np.ones(n,bool),**{k:stages==k for k in PERIODS}}
    for j,k in enumerate(['close1','close2']):
        when=ledger[j]['tick']
        periods[k]=tags['tick']==(when if when is not None else -1)
    extra={name:t[:,0]==i for i,name in enumerate(SENSOR)}
    extra['occluded']=np.isin(t[:,0],[1,2,3])
    extra['not_visible']=~v
    extra['rescued']=(~v)&h
    extra['neither']=(~v)&(~h)
    return v,h,t,parts,extra,periods,ledger

def rescue(st,r,parts,periods,ledger,v,h,t):
    columns=[]
    for p,select in periods.items():
        for part,vertices in parts.items():
            if part not in ('all','border','near','foot','grasp1','grasp2','policy64'):continue
            seen=v[select][:,vertices]
            head=h[select][:,vertices]
            total=seen.size
            if total:
                n=int((~seen).sum())
                a=int((~seen&head).sum())
                c=int((seen&~head).sum())
                b=int((~seen&~head).sum())
                src=t[select,0][:,vertices]
                block=[int((src==k).sum()) for k in range(len(SENSOR))]
            else:
                n=a=b=c=0
                block=[0]*len(SENSOR)
            assert a+b==n
            columns.append(dict(**which(r),period=p,part=part,n=n,count=total,frames=seen.shape[0] if total else 0,
                rescued=a,neither=b,top_only=c,ratio=100*a/n if n else None,
                **dict(zip(SENSOR,block))))
    return columns

def run(pool,dest=None):
    start=time.perf_counter()
    st=Study(pool,dest)
    episode,diagnosis,closure,point,frame=[],[],[],[],[]
    q=st.q
    perframe=defaultdict(list)
    for r in st.rr:
        sl=st.ix(r)
        xyz=q[sl]
        v,h,t,parts,extra,periods,ledger=rectangles(st,r)
        diagnosis+=rescue(st,r,parts,periods,ledger,v,h,t)
        for item in ledger:
            target=item['tick']
            j=(target-r['first'])//5 if target is not None else None
            sel=item['near']
            a=v[j,sel] if target is not None else np.array([],bool)
            b=h[j,sel] if target is not None else np.array([],bool)
            closure.append(dict(**which(r),grasp=item['grasp'],status=item['status'],tick=target,
                ids=' '.join(map(str,item['ids'])),neighborhood=int(sel.sum()),visible=int(a.sum()),
                head=int(b.sum()),rescued=int((~a&b).sum()),neither=int((~a&~b).sum())))
        tick=st.data['tick'][indices(r)]
        phases=st.data['phase'][indices(r)]
        perframe['tick'].append(tick)
        perframe['phase'].append(phases)
        perframe['episode'].append(np.full(len(xyz),r['idx']))
        perframe['top_visible'].append(v.sum(1))
        perframe['head_rescued'].append((~v&h).sum(1))
        for method,pred in st.estimates(r):
            if method=='truth':continue
            dist=np.linalg.norm(pred-xyz,axis=2)*1000.
            assert np.isfinite(dist).all()
            pf=dist.mean(1)
            perframe[method].append(pf)
            perframe[method+'_p95'].append(np.quantile(dist,.95,axis=1).astype('f'))
            for k in ['near','foot','policy64','grasp1','grasp2']:
                subset=dist[:,parts[k]]
                perframe[method+'_'+k].append(subset.mean(1) if subset.size else np.full(len(pf),np.nan,'f'))
            frame.append(dict(**fingerprint(r,method),frames=len(pf),mean=pf.mean(),worst_mm=pf.max(),
                    tick=int(tick[pf.argmax()]),phase=phases[pf.argmax()]))
            point.append(dict(**fingerprint(r,method),values=dist.mean(0)))
            for p,select in periods.items():
                selected=dist[select]
                for k,mask in {**parts,**extra}.items():
                    if mask.ndim==2:
                        m=mask[select]
                        vals=selected[m]
                        nframe=int(m.any(1).sum())
                    else:
                        vals=selected[:,mask]
                        nframe=len(selected) if mask.any() else 0
                    episode.append(dict(**fingerprint(r,method),period=p,part=k,frames=nframe,
                        available=int(select.sum()),**stats(vals)))
        print(r['episode'],r['n'],round(time.perf_counter()-start,2),flush=True)
    np.savez_compressed(st.p/'frames.npz',**{k:np.concatenate(z) for k,z in perframe.items()})
    np.savez_compressed(st.p/'by_material.npz',**{k:np.stack([x[k] for x in point]) for k in point[0]})
    table(st.p/'peaks.csv',frame)
    table(st.p/'geometry_episodes.csv',episode)
    summary=nested(episode,['method','period','part'],['mean','median','p95'],['frames','available','n'])
    table(st.p/'geometry.csv',summary)
    table(st.p/'closure.csv',closure)
    table(st.p/'visibility_episodes.csv',diagnosis)
    both=nested(diagnosis,['period','part'],['ratio'],['count','n','frames','rescued','neither','top_only',*SENSOR])
    for row in both:
        row['pooled_ratio']=100*row['rescued']/row['n'] if row['n'] else None
    table(st.p/'visibility.csv',both)
    for x in summary:
        if x['group']=='all' and x['period']=='all' and x['part'] in ('all','near','grasp2','occluded'):
            print(x['method'],x['part'],x['mean'],x['p95'],x.get('worst_episode'),flush=True)
    print('GEOMETRY_OK',pool,len(st.rr),st.n,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pool',choices=['demo','validation','comparison','train'])
    p.add_argument('--dir',type=Path)
    o=p.parse_args()
    run(o.pool,o.dir)
