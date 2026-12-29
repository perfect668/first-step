"""Locate a known material edge on identical images. The static test never counts as execution."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,time,os
import numpy as np
from common9 import Z,read,sha,table,nominal,load,dump,digest
from functools import lru_cache
from clipdata93 import Clip,catalog
from rig93 import *
import fuse93
from fuse93 import features,masked,reconcile,weights,SETTINGS
from cloth import Grip
from pinch import capture,LINES
from motion import CLOSED,tf
import policy,regrasp

def selected(r):
    p=Path(r['path'])
    name='rescan' if r['grasp']==2 else 'scan'
    items=read(p/('observer.json' if r['prefix']!='M7' else 'events.json'))
    item=next(e['selected'] for e in items if e['event']==name)
    if isinstance(item,int):return item,None
    return item['i'],item['angle']

def edge_pair(key,g):
    return np.array([key,key+(31 if g==1 else 1)])

def edge_metrics(q,gt,ids,T):
    cur=q[ids].astype('d')
    ref=gt[ids].astype('d')
    err=(cur-ref)*1e3
    X=err.mean(0)@T[:3,:3]
    t,u=np.diff(cur,axis=0)[0],np.diff(ref,axis=0)[0]
    angle=np.degrees(np.arctan2(np.linalg.norm(np.cross(t,u)),t@u))
    return dict(midpoint=np.linalg.norm(X),tangent=X[0],normal=X[1],approach=X[2],angle=angle,
                normal_abs=abs(X[1]),approach_abs=abs(X[2]),endpoint=np.linalg.norm(err,axis=1).mean(),
                height=err.mean(0)[2],height_abs=abs(err.mean(0)[2]))

def contact(q,ids,T):
    # Report the targeted material even if another edge or a vertex is actually bound.
    a,b=(q[ids].astype('d')-T[:3,3])@T[:3,:3]*1000.
    if min(a[0],b[0])>-8 or max(a[0],b[0])<8:return dict(span=0)
    d=a+(b-a)*((LINES*1e3-a[0])/(b[0]-a[0]))[:,None]
    depth=-d[:,2]
    normal=float(abs(d[:,1]).max())
    return dict(span=1,min_mm=float(min(depth)),max_mm=float(max(depth)),offset_mm=normal,
                margin_mm=float(min(min(depth),12.-max(depth),2.-normal)))

@lru_cache(1)
def setup():return nominal()

def bench(input_args):
    pool,r,subset,sweep=input_args
    clip=Clip(pool,r)
    q0=clip.prior()
    label=load(clip.path/'targets.npz')['q']
    key,angle=selected(r)
    ids=edge_pair(key,r['grasp'])
    T=clip.p['tip'][2]
    cfg,mesh=setup()
    rows=[]
    for idx in subset:
        q=q0[idx]
        gt=label[idx]
        xyz,all_data=features(q,clip.sample(idx),True)
        for mode in ('V0','VT','VH','VB'):
            if mode not in ('V0','VB') and sweep:continue
            samples=masked(all_data,mode) if mode!='V0' else None
            for variant,w in sweep_params(sweep,mode):
                if mode!='V0':
                    qf,diag,_=reconcile(xyz,samples,w)
                else:qf=q
                row=dict(scene=r['scene'],pool=pool,key=r['key'],episode=r['episode'],step=['scan','track','close'][idx],
                   grasp=r['grasp'],tick=clip.t[idx],edge=int(key),mode=mode,variant=variant,real=int(bool(r['actual'])),
                   **edge_metrics(qf,gt,ids,T))
                if idx==1:
                    if r['grasp']==1:
                        opts=policy.near_plan(qf,mesh,cfg['target'],tracked=key)
                        direction=opts[0]['R']
                        goal=tf(opts[0]['p']+direction[:,2]*.00023,direction)
                    else:
                        goal=regrasp.aim(regrasp.observe_edge(qf,key,angle))
                    # Isolated geometry, zero motion, no IK. No statement about actual grasp.
                    test=contact(label[2],ids,goal)
                    row.update(static_window=int(test.get('margin_mm',-1)>=0),static_span=test['span'],
                               static_margin=test.get('margin_mm'))
                if idx==2:
                    g=Grip.empty(T,CLOSED)
                    capture(g,qf,mesh)
                    row.update(captured=int(bool(len(g.ids))),match=int(bool(len(g.ids)) and g.ids.tolist()==r['actual']))
                rows.append(row)
    return rows

def sweep_params(sweep,mode):
    w0=SETTINGS['tuning_start'] if sweep else SETTINGS['weights']
    yield 'reference',weights(w0)
    if sweep=='mix' and mode!='V0':
        for c in (.4,.85,1.3):
            for z in (1.,2.5):
                for bend,coh in ((.06,.038),(.12,.07),(.22,.13)):
                    for p in (.01,.02):
                        yield f'mix_{c}_{z}_{bend}_{p}',weights(dict(w0,prior=p,bend=bend,coherence=coh,colour=c,depth_jump=z))
    elif sweep and mode!='V0':
        for name,par in [
            ('less_prior',dict(prior=.002)),('more_prior',dict(prior=.03)),
            ('smooth',dict(coherence=.06,bend=.10)),('flex',dict(coherence=.006,bend=.01)),
            ('stiffer',dict(length=.85)),('soft',dict(length=.08)),
            ('less_colour',dict(colour=.85)),('more_colour',dict(colour=5.5)),
            ('less_jump',dict(depth_jump=.25)),('more_jump',dict(depth_jump=3.)),
            ('light_plane',dict(strip=.55)),('more_plane',dict(strip=3.)),
            ('smooth_low_prior',dict(coherence=.05,bend=.08,prior=.002)),
            ('contours',dict(depth_jump=2.,colour=3.,prior=.003)),
            ('precise',dict(bend=.05,prior=.002,length=.58,coherence=.009,colour=4.,strip=3.,depth_jump=2.))]:
            yield name,weights(dict(w0,**par))

def aggregate(rows):
    fields=['midpoint','normal_abs','approach_abs','height_abs','angle','approach','normal']
    buckets={}
    for x in rows:
        key=tuple(x[k] for k in ['pool','variant','mode','step','grasp'])
        buckets.setdefault(key,[]).append(x)
    output=[]
    for k,rr in buckets.items():
        s=dict(zip(['pool','variant','mode','step','grasp'],k))
        s['n']=len(rr)
        for field in fields:
            a=np.array([x[field] for x in rr])
            s[field+'_median'],s[field+'_p95']=np.quantile(a,[.5,.95])
        for name in ('static_window','captured','match'):
            if name in rr[0]:s[name]=sum(x[name] for x in rr)
        output.append(s)
    return output
def run(args):
    dst=Z/'dev'/args.label
    dst.mkdir(exist_ok=True,parents=True)
    assert not (dst/'bench.csv').is_file()
    jobs=[]
    for split in args.pools:
        for r in catalog(split):
            if not (Z/'clips'/split/'raw'/r['key']/'q0.npz').exists():
                if args.ready:continue
                raise RuntimeError('missing diagnostic '+split+r['key'])
            jobs.append((split,r,[1] if args.sweep else [0,1,2],args.sweep))
    print('start',len(jobs),'clips',flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        rows=[x for group in pool.map(bench,jobs) for x in group]
    summary=aggregate(rows)
    table(dst/'bench.csv',rows)
    table(dst/'summary.csv',summary)
    dump(dst/'method.json',dict(arguments=vars(args),program=sha(__file__),library=sha(Z/'lib/surface93.so'),
          solver=sha(fuse93.__file__),parameters={k:w for k,w in sweep_params(args.sweep,'VB')},clips=len(jobs)))
    for d in summary:
        if args.sweep and d['grasp']==2:continue
        print(d['variant'],d['mode'],d['step'],d['grasp'],d['n'],
            ' '.join(f'{d[f+"_median"]:.3f}/{d[f+"_p95"]:.3f}' for f in ['midpoint','normal_abs','approach_abs','angle']),
            d.get('static_window',d.get('match','')))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('pools',nargs='+',choices=['train','validation'])
    p.add_argument('--sweep',nargs='?',const='axis',choices=['axis','mix'])
    p.add_argument('--ready',action='store_true')
    p.add_argument('--workers',default=3,type=int)
    run(p.parse_args())
