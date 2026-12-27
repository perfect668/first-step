"""Reconstruct each M7 release window from its original de-duplicated ticks."""
import numpy as np
from common9 import E,O,load,rows,read,table,Z,dump,sha

def run():
    f=E/'evidence/comparison/coverage.npz'
    m=load(f)
    result=[]
    detail=[]
    for r in rows(E/'evidence/episodes.csv'):
        if r['pool']!='comparison':continue
        idx=int(r['idx'])
        path=O/r['episode']
        motion=load(path/'motion.npz')
        allchecks=[e for e in read(path/'events.json') if e['event']=='spread_check']
        checks={}
        for e in allchecks:
            t=e['tick']
            assert t not in checks or checks[t]==e['fraction']
            checks[t]=e['fraction']
        if not checks:continue
        gt=est=None
        positions=[]
        for t,v in sorted(checks.items()):
            j,=np.flatnonzero((m['tick']==t)&(m['episode']==idx))
            i,=np.flatnonzero(motion['tick']==t)
            x=float(motion['tip'][i,0,3])
            a,b=[float(m[z][j,0]) for z in ('truth','rgb')]
            assert abs(100*v-a)<1.e-4,(r['episode'],t,v,a)
            positions.append(x)
            ta=x>.690 and v>=.987
            tb=x>.690 and b>=98.7
            if ta and gt is None:gt=t
            if tb and est is None:est=t
            detail.append(dict(episode=r['episode'],tick=t,tip_x=x,fraction=v,gt_pct=a,rgb_pct=b,
                               gt_trigger=int(ta),rgb_trigger=int(tb)))
        rel=[e['tick'] for e in read(path/'events.json') if e['event']=='release'][-1]
        assert rel==(gt if gt is not None else max(checks))
        delta=est-gt if est is not None and gt is not None else None
        result.append(dict(episode=r['episode'],first=min(checks),last=max(checks),
             events=len(allchecks),unique=len(checks),duplicates=len(allchecks)-len(checks),
             truth=gt,rgb=est,release=rel,delta_ticks=delta,gt_end=int(gt is None),rgb_missing=int(est is None),
             x_max=max(positions),entered=int(max(positions)>.690),miss=int(gt is not None and est is None)))
    assert len(result)==9 and sum(r['entered'] for r in result)==8
    assert sum(r['miss'] for r in result)==5 and sum(r['gt_end'] for r in result)==2
    assert sum(r['delta_ticks']==-20 for r in result)==1
    sub=[r for r in rows(E/'evidence/comparison/scan_episodes.csv')
         if r['method']=='rgb' and r['pred_found']=='1']
    blocked=[r['episode'] for r in sub if r['blocked_on_truth']=='1']
    assert len(sub)==14 and len(blocked)==6
    dst=Z/'dev/old'
    dst.mkdir(exist_ok=True,parents=True)
    table(dst/'windows.csv',result)
    table(dst/'checks.csv',detail)
    dump(dst/'checks.json',dict(sha=sha(f),trajectories=len(result),windows=8,gt_crossed=7,ticks=len(detail),
            candidates=len(sub),blocked=blocked,missed_gt=5,raw_no_trigger=7,earlier_20=1))
    print(result)
if __name__=='__main__':run()
