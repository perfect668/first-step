"""Development-side study of re-extracting correspondences on an updated mesh.
Diagnostic only. Same closure tool frame, edge and exposure for all estimates.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from common9 import Z,dump,table,load,sha,read
from clipdata93 import Clip,catalog
from bench93 import selected,edge_pair,edge_metrics,contact,aggregate,setup
from fuse93 import features,reconcile,weights,SETTINGS
from choice93 import loss
from rig93 import restrict
from pinch import capture
from motion import CLOSED,tf
from cloth import Grip
from condition9 import crossings
import policy,regrasp

def study(item):
    pool,r,protect=item
    from constraints93 import limit
    c=Clip(pool,r)
    q0=c.prior()
    key,angle=selected(r)
    ids=edge_pair(key,r['grasp'])
    target=load(c.path/'targets.npz')['q']
    cfg,m=setup()
    data=[]
    for i in (1,2):
        packet=c.sample(i)
        T=c.p['tip'][2]
        for mode in ('VB','VT'):
            p=restrict(packet,mode)
            q=q0[i]
            for repeat in (1,2,3):
                xyz,feat=features(q,p)
                q,d,_=reconcile(xyz,feat)
                guard={}
                if protect:
                    q,scale,glog=limit(q0[i],q)
                    guard=dict(reduced=glog['corrected'],reverted=glog['cancelled'],n=glog['passes'],
                        edge_reduced=int((scale[ids]<1).sum()))
                g=Grip.empty(T,CLOSED)
                cap=capture(g,q,m)
                if r['grasp']==1:
                    a=policy.near_plan(q,m,cfg['target'],tracked=key)[0]
                    goal=tf(a['p']+a['R'][:,2]*.00023,a['R'])
                else:goal=regrasp.aim(regrasp.observe_edge(q,key,angle))
                win=contact(target[2],ids,goal).get('margin_mm',-1)>=0
                delta=np.linalg.norm(q-target[i],axis=1)*1e3
                row=dict(pool=pool,scene=r['scene'],key=r['key'],mode=mode,variant=repeat,
                    step=['','track','close'][i],grasp=r['grasp'],capture=cap['method'],captured=int(bool(len(g.ids))),
                    match=int(bool(len(g.ids)) and g.ids.tolist()==r['actual']),static_window=int(win),
                    mpve=delta.mean(),foot=delta[-31:].mean(),near=delta[::31].mean(),cross=crossings(q),
                    plane=int((d[ids,:2]>.05).sum()),colour=int((d[ids,2:4]>.05).sum()),
                    **guard,**edge_metrics(q,target[i],ids,T))
                data.append(row)
    return data

if __name__=='__main__':
    import sys
    protect='--protected' in sys.argv
    jobs=[(p,r,protect) for p in ('train','validation') for r in catalog(p)]
    out=Z/'dev'/('protected' if protect else 'geometry')
    out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(4) as ex:
        rr=[x for batch in ex.map(study,jobs) for x in batch]
    table(out/'iterative.csv',rr)
    summary=aggregate(rr)
    for r in summary:
        items=[x for x in rr if all(r[k]==x[k] for k in ('pool','variant','mode','step','grasp'))]
        r.update(loss=loss(r),**{k:np.mean([x[k] for x in items]) for k in ('mpve','cross','foot','near')})
        if r['mode']=='VB':
            print(r['pool'],r['step'],r['grasp'],r['variant'],
              *(round(float(r[k]),3) for k in ('loss','normal_abs_median','approach_abs_median','angle_median',
                  'mpve','cross','foot','static_window','match')),flush=True)
    table(out/'iterative_summary.csv',summary)
    dump(out/'spec.json',dict(protected=protect,settings=SETTINGS,n=len(jobs),lib=sha(Z/'lib/surface93.so')))
