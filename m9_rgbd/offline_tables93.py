"""Aggregate exact frame-level offline errors. Never reinterpret static geometry as a hold."""
from collections import defaultdict,Counter
from pathlib import Path
import argparse,time
import numpy as np
from common9 import Z,R,load,sha,read,rows,dump,table
from reduce93 import COV,VIEWS,REGIONS,FEATURES
from offline93 import output,key,MODES
VERSIONS=('fused','used')
VALID=('edge_min','edge_max','edge_mad','extreme_edges','flips_q0','opposite_truth','intersections')
SCOPE=('all','unique')
def quantile(a):
    a=np.asarray(a,dtype='d')
    finite=a[np.isfinite(a)]
    if len(finite):
        p50,p95=np.quantile(finite,[.5,.95])
        return len(finite),float(finite.mean()),float(p50),float(p95)
    return 0,None,None,None

def fields(x):
    n,mean,median,p95=quantile(x)
    return dict(n=n,mean=mean,p50=median,p95=p95)

def stats_matrix(a,names):
    assert a.ndim==2
    p=np.quantile(a,[.50,.95],axis=0)
    return {k+'_'+suffix:float(v) for (suffix,x) in [('median',p[0]),('p95',p[1]),('mean',a.mean(0))]
             for k,v in zip(names,x)}

def collect(pool,partial=False):
    data=defaultdict(list)
    files=[];coverage=[]
    for r in read(R/'episodes.json'):
        if r['pool']!=pool:continue
        p=Z/'reduced'/pool/key(r)
        if partial and not (p/'complete.json').exists():continue
        receipt=read(p/'complete.json')
        assert receipt['errors']==sha(p/'errors.npz') and receipt['coverage']==sha(p/'coverage.csv')
        assert receipt['input']==sha(output(r)/'complete.json')
        assert read(output(r)/'complete.json')['info']==sha(output(r)/'diagnostic.npz')
        errs=load(p/'errors.npz')
        diag=load(output(r)/'diagnostic.npz')
        assert np.array_equal(errs['tick'],diag['tick'])
        for k,x in {**errs,**diag}.items():
            data[k].append(x)
        for k in ('scene','episode','idx'):data[k].append(np.repeat(r[k],r['n']))
        for x in rows(p/'coverage.csv'):
            x['unique']=int(errs['unique'][(int(x['tick'])-r['first'])//5])
            coverage.append(x)
        files.append(dict(**{k:r[k] for k in ('scene','episode','idx','pool','n','start')},
                      unique=int(errs['unique'].sum()),archive=sha(output(r)/'complete.json'),reduction=sha(p/'complete.json')))
    if not files:return None,[],[]
    data={k:np.concatenate(x) for k,x in data.items()}
    data['pool']=pool
    if not partial:
        ref=read(Z/'inventory.json')['pools'][pool]
        assert len(data['tick'])==ref['frames'] and data['unique'].sum()==ref['unique']
        assert len(files)==ref['episodes'] and len(np.unique(data['scene']))==ref['scenes']
    return data,coverage,files

def scopes(d):
    yield 'all',np.arange(len(d['tick']))
    yield 'unique',np.flatnonzero(d['unique'])

def grid_tables(d,buf):
    for scope,indices in scopes(d):
        bins=[('pool','all',indices)]
        bins.extend(('period',s,indices[d['period'][indices]==s]) for s in np.unique(d['period']))
        bins.extend(('scene',s,indices[d['scene'][indices]==s]) for s in np.unique(d['scene'][indices]))
        for grain,label,j in bins:
            if not len(j):continue
            a=d['means'][j]
            count=d['sizes'][j]
            for m,mode in enumerate(MODES):
                for v,version in enumerate(VERSIONS):
                    base=dict(pool=d['pool'],scope=scope,grain=grain,label=label,mode=mode,version=version,frames=len(j))
                    for k,region in enumerate(REGIONS):
                        for l,visibility in enumerate(('all',*VIEWS)):
                            if grain=='scene' and l!=0:continue
                            err=a[:,m,v,k,l]
                            n=count[:,k,l]
                            p=fields(err)
                            buf['surface'].append(dict(**base,region=region,visibility=visibility,
                                vertices=int(n.sum()),mpve_mm=float(np.nansum(err*n)/n.sum()) if n.sum() else None,**p))
                    if grain!='scene':
                        h=d['validity'][j,m,v]
                        buf['shape'].append(dict(**base,**stats_matrix(h,VALID),
                            any_flip_q0=int((h[:,4]>0).sum()),any_self=int((h[:,6]>0).sum()),
                            max_crossings=int(h[:,6].max()),worst_min=float(h[:,0].min()),worst_max=float(h[:,1].max())))
                if grain=='scene':continue
                missing=d['missing'][j]
                fn=d['fallback'][j,m]
                s=d['supported'][j,m]
                steps=d['steps'][j,m]
                c=d['conflict'][j,m]
                bad=d['guarded'][j,m]
                rep=dict(pool=d['pool'],scope=scope,grain=grain,label=label,mode=mode,frames=len(j),
                    top_invalid_frac=float(missing[:,0].mean()),head_invalid_frac=float(missing[:,1].mean()),
                    top_empty=int((missing[:,0]>=1.).sum()),head_empty=int((missing[:,1]>=1.).sum()),
                    unavailable=int((s.sum(1)==0).sum()) if m else None,
                    fallback=int(fn.sum()) if m else None,rate=float(fn.mean()) if m else None,
                    conflicts=int(c.sum()),conflict_frames=int((c>0).sum()),
                    unsupported_frac=float(d['unsupported'][j,m].mean()/1891.) if m else None,
                    rgb_rejections=int(d['contour_reject'][j,m].sum()),
                    avg_top_planes=s[:,0].mean(),avg_head_planes=s[:,1].mean(),
                    avg_top_colour=s[:,2].mean(),avg_head_colour=s[:,3].mean(),
                    head_colour_frames=int((s[:,3]>0).sum()),mean_top_jump=steps[:,0].mean(),mean_head_jump=steps[:,1].mean(),
                    attenuated=int(d['corrected'][j,m].sum()),reverted=int(d['cancelled'][j,m].sum()),
                    local_flip_fixes=int(bad[:,0].sum()),strain_fixes=int(bad[:,1].sum()),pair_fixes=int(bad[:,2].sum()),
                    moved=float(d['moved'][j,m].mean()),projection_mm=float(d['mean_mm'][j,m].mean()))
                buf['evidence'].append(rep)

def target_tables(d,buf):
    for scope,indices in scopes(d):
        for grasp in (1,2):
            j=indices[d['grasp'][indices]==grasp]
            times=[('all','current',j)]
            for part in ('scan','track','close'):
                ii=j[d['section'][j]==part]
                times.append((part,'current',ii))
                if part!='close':times.append((part,'closure',ii))
            for step,axes,idx in times:
                if not len(idx):continue
                src=d['err' if axes=='current' else 'err_close']
                mapped=idx[np.isfinite(src[idx,0,0,0])]
                if step=='close':
                    np.testing.assert_allclose(d['err_close'][mapped],src[mapped],atol=1.e-5,rtol=2.e-5)
                # Every row has the same measured hand and target, with or without depth.
                bins=[('all','all',mapped)]
                for v,name in enumerate(VIEWS):bins.append(('visibility',name,mapped[d['visibility'][mapped]==v]))
                for scene in np.unique(d['scene'][idx]):bins.append(('scene',scene,mapped[d['scene'][mapped]==scene]))
                for kind,label,jj in bins:
                    if not len(jj):
                        if kind!='scene':
                            buf['absent'].append(dict(pool=d['pool'],scope=scope,grasp=grasp,step=step,axes=axes,
                                kind=kind,label=label,n=0))
                        continue
                    data=src[jj]
                    assert np.isfinite(data).all()
                    for m,mode in enumerate(MODES):
                        for v,version in enumerate(VERSIONS):
                            arr=data[:,m,v].astype('d')
                            values=np.concatenate([arr,abs(arr[:,1:5])],axis=1)
                            metrics=stats_matrix(values,[*FEATURES,*[k+'_abs' for k in FEATURES[1:5]]])
                            geo=d['means'][jj,m,v,3,0]
                            rec=dict(pool=d['pool'],scope=scope,grasp=grasp,step=step,axes=axes,kind=kind,label=label,
                                mode=mode,version=version,n=len(jj),scenes=len(np.unique(d['scene'][jj])),
                                no_target=int(len(idx)-len(mapped)) if kind=='all' else None,
                                target60_median=float(np.median(geo)),target60_p95=float(np.quantile(geo,.95)),**metrics)
                            name='edge_scene' if kind=='scene' else 'edge'
                            buf[name].append(rec)
                            if step in ('track','close') and kind=='all' and axes==('closure' if step=='track' else 'current'):
                                buf['keyframes'].append(rec)

def cov_tables(rr,buf):
    for scope in SCOPE:
        buckets=defaultdict(list)
        for r in rr:
            if scope=='unique' and not r['unique']:continue
            key=tuple(r[k] for k in ('pool','stage','zone','mode','version'))
            buckets[key].append(r)
        for (pool,stage,zone,mode,version),data in buckets.items():
            def values(tag):return [float(x[tag]) for x in data if x[tag]!='']
            d=dict(pool=pool,scope=scope,stage=stage,zone=zone,mode=mode,version=version,n=len(data),
                  scenes=len({x['scene'] for x in data}))
            for k in ['actual_percent','estimate_percent','error_pp','abs_pp','disagreement_pp','lost_error_pp','lost_abs_pp']:
                n,mean,p50,p95=quantile(values(k))
                d.update({f'{k}_mean':mean,f'{k}_median':p50,f'{k}_p95':p95})
                if k=='lost_abs_pp':d['n_exposure']=n
            buf['coverage'].append(d)
    buf['coverage_all'].extend(rr)

def run(partial=False):
    buf=defaultdict(list)
    dest=Z/('preview_tables' if partial else 'summary/offline')
    dest.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    for pool in ('train','validation','comparison'):
        d,coverage,files=collect(pool,partial)
        if not files:
            assert partial
            continue
        buf['manifest'].extend(files)
        grid_tables(d,buf)
        target_tables(d,buf)
        cov_tables(coverage,buf)
        print(pool,len(d['tick']),int(d['unique'].sum()),round(time.monotonic()-start,2),flush=True)
        del d
    for keyname,records in buf.items():
        if records:table(dest/(keyname+'.csv'),records)
    if not partial:
        assert sum(int(r['n']) for r in buf['manifest'])==92042 and len(buf['manifest'])==152
        assert len(buf['keyframes'])==3*2*2*2*4*2
    dump(dest/'aggregate.json',dict(preview=partial,elapsed=time.monotonic()-start,source=sha(__file__),
        episodes=len(buf['manifest']),frames=sum(int(r['n']) for r in buf['manifest']),
        tables={k:dict(rows=len(v),sha=sha(dest/(k+'.csv'))) for k,v in buf.items() if v}))
    return dest
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--ready',action='store_true')
    run(p.parse_args().ready)
