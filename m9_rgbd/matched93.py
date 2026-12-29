"""Post-run image ablations at recorded poses, including *actual* S1 folds.
No model training, command proposals, binding changes, validation threshold
search, physics step or counterfactual success count. The source trajectory
is a conditioning variable: the four source groups are never pooled.
"""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from types import SimpleNamespace
from pathlib import Path
import argparse
import numpy as np
from common9 import Z,load,read,sha,dump,digest,nominal,table,array_sha
from rig93 import packet,CHANNELS
from clips93 import read_images
from fuse93 import fuse,SETTINGS
from cloth import Grip
from condition9 import condition
from bench93 import edge_metrics
from evaluate93 import GROUPS,select
from regrasp import search

MODES=('V0','VT','VH','VB')
PAIRS=(('VT','V0'),('VH','V0'),('VB','VT'),('VB','VH'))
ERRORS=('all_mm','near_mm','foot_mm','midpoint','normal_abs','approach_abs','height_abs','angle')
@lru_cache(1)
def setup():return nominal()

def geometric_edges(q):
    cfg,mesh=setup()
    a=SimpleNamespace(q=q,env=SimpleNamespace(mesh=mesh),cfg=cfg)
    return sorted({int(x['i']) for x in search(a)})

def frames(record,c):
    """With no actual close still retain the scan, but never invent a target."""
    for grasp,field in [(1,'S0'),(2,'S1')]:
        start=record[field+'_tick']
        if start is None:continue
        target=c.get(grasp)
        yield grasp,'scan',start,target
        if target:
            close=target['tick']
            yield grasp,'track',close-(10 if grasp==1 else 5),target
            yield grasp,'close',close,target

def analyse(job):
    base,r,contacts=job
    p=base/r['key']/r['group']
    assert r['proof']==sha(p/'complete.json')
    source=r['group']
    expected=SETTINGS['group'][source][0]
    k=read(p/'camera.json')['native']
    live=read(p/'acquire.json')['render']
    obs=select(read(p/'observer.json'),'observation')
    state=load(p/'frames.npz')
    arch=load(p/'estimate.npz')
    _,mesh=setup()
    items=[]
    for n,step,tick,close in frames(r,contacts):
        j=int(np.searchsorted(arch['tick'],tick))
        i=(tick-1440)//5
        assert arch['tick'][j]==state['tick'][i]==obs[j]['tick']==live[j]['tick']==tick
        assert not obs[j]['grip']['ids'] and not obs[j]['pending']
        gt=state['q'][i]
        sensor=live[j]
        file=p/'images'/(str(tick)+'.zst')
        assert sensor['archive']==sha(file)
        images=read_images(file)
        assert {ch:array_sha(img) for ch,img in images.items()}==sensor['images']
        cal={}
        for ch in CHANNELS:
            cal[ch+'_K']=np.array(k[ch])
            cal[ch+'_T_bed_optical']=np.array(sensor['T'][ch])[None]
        first=arch['raw'][j]
        tool=arch['tip'][j]
        gap=arch['gap'][j]
        assert digest(first)==obs[j]['raw_hash']
        ref=geometric_edges(gt) if step=='scan' and n==2 else None
        for mode in MODES:
            raw=packet(tick,images,cal,0,mode)
            qf,diag,fit=fuse(first,raw,mode)
            u,_=condition(qf,Grip.empty(tool,gap),mesh)
            if mode==expected:
                np.testing.assert_array_equal(qf,arch['fused'][j])
                np.testing.assert_array_equal(u,arch['used'][j])
                np.testing.assert_array_equal(diag,arch['diag'][j])
            d=np.linalg.norm(u.astype('d')-gt.astype('d'),axis=1)*1000
            rec=dict(key=r['key'],source=source,grasp=n,step=step,tick=tick,mode=mode,
                     executed=int(mode==expected),image_packet=sensor['archive'],q0=digest(first),
                     q_used=digest(u),all_mm=d.mean(),near_mm=d[::31].mean(),foot_mm=d[1860:].mean(),
                     fallback=int(fit.get('fallback',False)),conflicts=fit.get('n_conflict',0),
                     head_colour=fit.get('n_colour',[0,0])[1],target_from_close=int(close is not None))
            if close:
                ids=np.asarray(close['edge'],int)
                T=state['tip'][(close['tick']-1440)//5]
                rec.update(edge=' '.join(map(str,ids)),axes_tick=close['tick'],
                           **edge_metrics(u,gt,ids,T))
                if mode==expected and step=='close':
                    for tag in ERRORS[3:]:assert abs(rec[tag]-close[tag])<1.e-6
            if ref is not None:
                est=geometric_edges(u)
                rec.update(ref_segments=len(ref),estimated_segments=len(est),
                           common_segments=len(set(est)&set(ref)),distinct_segments=len(set(est)|set(ref)),
                           ref_ids=' '.join(map(str,ref)),estimated_ids=' '.join(map(str,est)))
            items.append(rec)
    return items

def summaries(data):
    by=defaultdict(dict)
    for r in data:
        k=(r['source'],r['grasp'],r['step'],r['key'])
        assert r['mode'] not in by[k]
        by[k][r['mode']]=r
    groups=defaultdict(list)
    for (source,n,step,key),d in by.items():
        assert set(d)==set(MODES) and sum(x['executed'] for x in d.values())==1
        assert len({(x['tick'],x['image_packet'],x['q0'],x.get('edge')) for x in d.values()})==1
        groups[source,n,step].append(d)
    result=[]
    for (source,n,step),cases in sorted(groups.items()):
        for tag in ERRORS:
            valid=[x for x in cases if tag in x['V0']]
            if not valid:continue
            for new,old in PAIRS:
                a=np.array([x[old][tag] for x in valid])
                b=np.array([x[new][tag] for x in valid])
                ids=lambda flag:' '.join(x[old]['key'] for x,t in zip(valid,flag) if t)
                result.append(dict(source=source,grasp=n,step=step,metric=tag,pair=new+'-'+old,n=len(a),
                    included=len(cases),old_p50=np.median(a),new_p50=np.median(b),
                    old_p95=np.quantile(a,.95),new_p95=np.quantile(b,.95),paired_delta_p50=np.median(b-a),
                    lower=int((b<a).sum()),tied=int((a==b).sum()),higher=int((b>a).sum()),
                    lower_ids=ids(b<a),tied_ids=ids(a==b),higher_ids=ids(b>a)))
    return result

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--dev',action='store_true')
    a.add_argument('-j',type=int,default=3)
    args=a.parse_args()
    base=Z/('dev/gpilot' if args.dev else 'formal')
    s=base/'audit' if args.dev else Z/'summary'
    rr=read(s/'episodes.json')
    cc=read(s/'closes.json')
    assert len(rr)==(4 if args.dev else 80)
    jobs=[(base,r,{c['grasp']:c for c in cc if c['key']==r['key'] and c['group']==r['group']}) for r in rr]
    data=[]
    with ProcessPoolExecutor(args.j) as pool:
        for j,item in enumerate(pool.map(analyse,jobs),1):
            data.extend(item)
            if j%4==0:print('Checked',j,'branches',len(data)//4,'acquired states',flush=True)
    reports=summaries(data)
    assert len(data)==4*(len(rr)+sum(r['s1_reached'] for r in rr)+len(cc)*2)
    dest=s/'online'
    dest.mkdir(exist_ok=True)
    table(dest/'matched_frames.csv',data)
    table(dest/'matched_effects.csv',reports)
    dump(dest/'matched.json',dict(source=sha(__file__),episodes=len(rr),frames=len(data)//4,
         observed=sum(r['executed'] for r in data),hashes={k:sha(dest/k) for k in ['matched_frames.csv','matched_effects.csv']}))

if __name__=='__main__':main()
