"""Scoring of the uncompressed diagnostic forks including historical S1 replays.
Original bindings, visibility and local offsets are read only on the scoring side.
"""
from collections import Counter
from pathlib import Path
import time
import numpy as np
from common9 import Z,R,read,load,sha,table,dump,nominal,digest
from clipdata93 import Clip,catalog
from clips93 import renderer
from camera_check7 import physical_scene,hit_test
from audit import forward
from condition9 import condition
from fuse93 import all_modes
from verify_grip93 import propose
from rig93 import TR,HR
from bench93 import selected,edge_pair,edge_metrics,contact
from diagnostic93 import confusion,compare
from cloth import Grip

def visible(pool,r,c,gt,chosen):
    if pool!='history':
        i=r['idx']
        with np.load(R/'visibility'/f'{i:03d}.npz') as z:
            assert z['tick'][r['i']]==r['tick']
            return z['tag'][r['i']][:,chosen]==0
    engine,kin=renderer()
    engine.rig.t=forward(kin,c.p['j'],c.p['gap'])
    scene=physical_scene(engine,gt[2],2)
    data=hit_test(scene,engine.config,c.p,2)
    return np.stack([data[k]['line_of_sight'][chosen] for k in (TR,HR)])

def labels(pool,r,c,gt):
    k,_=selected(r)
    chosen=edge_pair(k,r['grasp'])
    truth=next(x for x in read(Path(r['path'])/'events.json') if x['event']=='close' and x['tick']==r['tick'])
    assert truth['ids']==r['actual']
    seen=visible(pool,r,c,gt,chosen)
    bin='both' if seen.all() else 'top_only' if seen[0].all() else 'head_only' if seen[1].all() else 'neither_complete'
    basic=dict(pool=pool,key=r['key'],grasp=r['grasp'],episode=r['episode'],scene=r['scene'],tick=r['tick'],
        extension=int(r['extension']),visible=bin,top_n=int(seen[0].sum()),head_n=int(seen[1].sum()),
        target=chosen.tolist(),actual_method=truth['method'],actual=int(bool(truth['ids'])),actual_ids=truth['ids'])
    if r['extension']:
        rec=read(Z/'clips'/pool/(r['key']+'.json'))
        assert rec['source']==r['hash'] and rec['steps']==12 and rec['verified24']==r['i']+1
        basic.update(prefix120=rec['prefix120'],verified24=rec['verified24'])
    return chosen,truth,basic

def main():
    assert (Z/'freeze.json').exists()
    out=Z/'summary/clips'
    out.mkdir(exist_ok=True,parents=True)
    data=[];decisions=[];matrix=[]
    _,mesh=nominal()
    start=time.monotonic()
    for pool in ('train','validation','history'):
        run=Z/'dev'/('history_review' if pool=='history' else 'guard2')
        for r in catalog(pool):
            c=Clip(pool,r)
            gt=load(c.path/'targets.npz')['q']
            assert sha(c.path/'targets.npz')==c.index['truth']
            ids,truth,base=labels(pool,r,c,gt)
            proof=read(run/pool/(r['key']+'.json'))
            assert proof['truth']==truth and proof['record']==r
            old,new=[proof['prediction'][k] for k in ('old','new')]
            t=c.p['tip'][2]
            prior=c.prior()
            for i in [0,1,2]:
                for mode,q,d,meta in all_modes(prior[i],c.sample(i),check=False):
                    used,log=condition(q,Grip.empty(c.p['tip'][i],c.p['gap'][i]),mesh)
                    for name,cur in [('fused',q),('used',used)]:
                        m=edge_metrics(cur,gt[i],ids,t)
                        gap=contact(cur,ids,t)
                        row=dict(**base,mode=mode,version=name,step=('scan','track','close')[i],frame=int(c.t[i]),
                          **m,slot_mm=gap.get('min_mm'),margin_mm=gap.get('margin_mm'))
                        data.append(row)
                    if i!=2:continue
                    g,u=propose(used,t,mesh)
                    est=dict(ids=g.ids.tolist(),method=u['method'],local_m=g.local.tolist())
                    if mode=='VB':
                        assert digest(used)==proof['prediction']['closed'] and est==old
                        final=new
                    else:
                        final=dict(est,label='held' if est['ids'] else 'empty',motion=None,reason=None)
                    e1,d1=compare(truth,est)
                    e2,d2=compare(truth,final)
                    decisions.append(dict(**base,mode=mode,old='held' if est['ids'] else 'empty',
                        old_method=est['method'],old_ids=est['ids'],old_exact=int(e1),old_local_max_mm=d1,
                        new=final['label'],new_method=final['method'],new_ids=final['ids'],new_exact=int(e2),
                        new_local_max_mm=d2,motion=final['motion'],reason=final['reason']))
        print(pool,'done',len(data),round(time.monotonic()-start,1),flush=True)
        for mode in ('V0','VT','VH','VB'):
            items=[x for x in decisions if x['pool']==pool and x['mode']==mode]
            for g in ([1,2,0] if pool!='history' else [2]):
                subset=[x for x in items if not g or x['grasp']==g]
                fields=[('all','all',subset)]
                for attr in ('actual_method','visible'):
                    for value in sorted(set(x[attr] for x in subset)):
                        fields.append((attr,value,[x for x in subset if x[attr]==value]))
                for by,value,a in fields:
                    for rule in (('old','motion','new') if mode=='VB' else ('old',)):
                        matrix.append(dict(pool=pool,mode=mode,grasp=g,by=by,value=value,**confusion(a,rule)))
    assert len(decisions)==4*(107+37+12)
    table(out/'classifications.csv',decisions)
    table(out/'geometry.csv',data)
    table(out/'matrix.csv',matrix)
    dump(out/'meta.json',dict(source=sha(__file__),elapsed=time.monotonic()-start,
        clips=len(decisions)//4,records=len(data),matrices=len(matrix),archive_hashes=[
          {f:sha(out/f) for f in ('classifications.csv','geometry.csv','matrix.csv')}]))
if __name__=='__main__':main()
