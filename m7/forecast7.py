"""Post hoc, one-control-step forecast accuracy for the action actually issued.

Do not score the remaining four open-loop actions against a trajectory that
replanned at the next observation. No imports from the simulator or controller.
"""
import argparse,csv
from pathlib import Path
import numpy as np
from common7 import HERE, read, dump, load, table, STAGES, REMOVE, TOTAL
from features7 import IDS
from measure7 import stats

equal = np.testing.assert_array_equal
TERMS = ('target','exposure','action','drift','stretch')


def samples(src,d,idx,lane):
    # Zero-based lane 8 is the network fallback, 9 is a tested mixture.
    candidate = np.load(src/'predicted_q.npy',mmap_mode='r',allow_pickle=False)
    with np.load(src/'frames.npz',allow_pickle=False) as f:
        ticks = f['tick']
        t = d['tick'][idx]+5
        row = np.searchsorted(ticks,t)
        equal(ticks[row],t)
        measured = f['q'][row][:,IDS]
    prediction = candidate[idx,lane,0][:,IDS]
    return dict(tick=t,prediction=prediction,observed=measured,lane=lane,material=IDS)


def case_records(folder,source=None,write=False):
    if not (folder/'decisions.npz').is_file():
        assert not read(folder/'timing.json')
        return []
    d = load(folder/'decisions.npz')
    idx = np.flatnonzero(~d['fatal'])
    lane = np.where(d['reason'][idx]=='',9,8)
    dest = folder/'one_step.npz'
    if source:
        expected = samples(source,d,idx,lane)
        if write:
            np.savez_compressed(dest,**expected)
    points = load(dest)
    if source:
        assert points.keys()==expected.keys()
        for k in expected:
            equal(points[k],expected[k])
    equal(points['material'],IDS)
    equal(points['lane'],lane)
    equal(points['tick'],d['tick'][idx]+5)
    assert d['ok'][idx,lane,0].all()
    a,b = points['prediction'],points['observed']
    assert a.shape==b.shape==(len(idx),len(IDS),3)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    saved = load(folder/'observations.npz')
    # The next actual input, when present, must be the observed end of the step.
    consecutive = (d['tick'][1:]-d['tick'][:-1])==5
    pairs = np.flatnonzero(consecutive)
    rows = np.searchsorted(idx,pairs)
    equal(idx[rows],pairs)
    equal(b[rows],saved['points'][pairs+1])
    fb = lane==8
    equal(a[fb],saved['forecast'][idx[fb],0])
    for j,k in enumerate(saved['rows']):
        if not d['fatal'][k]:
            p = int(np.searchsorted(idx,k))
            equal(a[p],saved['full'][j,lane[p],0,IDS])
    motion = load(folder/'motion.npz')
    end = points['tick']-1440
    equal(motion['tick'][end],points['tick'])
    np.testing.assert_allclose(motion['tip'][end],d['tips'][idx,lane,0],atol=2e-10,rtol=0.)
    coverage = load(folder/'coverage.npz')['count']
    actual = coverage[end].astype(int)
    predicted = d['covered'][idx,lane,0].astype(int)
    errors = (predicted-actual)*100./TOTAL
    shift = np.linalg.norm(a.astype(float)-b.astype(float),axis=-1)*1000
    rms = np.sqrt((shift**2).mean(1))
    peak = shift.max(1)
    current = saved['points'][idx].astype(float)
    move = 1000*np.sqrt(((current-b.astype(float))**2).sum(2).mean(1))
    terms = d['terms'][:,9].sum(1)-d['terms'][:,8].sum(1)
    records = []
    for j,i in enumerate(idx):
        phase = str(d['phase_name'][i])
        assert phase in STAGES
        tip = float(motion['tip'][end[j],0,3])
        enabled = phase in ('to_foot','drape') and tip>.690
        flip = enabled and ((predicted[j]/TOTAL>=.987)!=(actual[j]/TOTAL>=.987))
        rec = dict(case=folder.parent.name,tick=int(d['tick'][i]),end=int(points['tick'][j]),
                   phase=phase,executed_lane='reference' if fb[j] else 'mix',
                   predicted_count=int(predicted[j]),observed_count=int(actual[j]),
                   bias_pp=float(errors[j]),abs_pp=abs(float(errors[j])),
                   rms64_mm=float(rms[j]),max64_mm=float(peak[j]),
                   travel64_mm=float(move[j]),gate_open=int(enabled),gate_diff=int(flip))
        ref,mix = d['cost'][i,8:]
        if np.isfinite([ref,mix]).all():
            np.testing.assert_allclose(terms[i].sum(),mix-ref,atol=1.e-10,rtol=0)
            rec.update(delta_cost=float(mix-ref))
            rec.update({k:float(v) for k,v in zip(TERMS,terms[i],strict=True)})
        records.append(rec)
    return records


def summarize(items):
    issued = [r for r in items if r['executed_lane']=='mix' and 'delta_cost' in r]
    return dict(n=len(items),fallback=sum(r['executed_lane']=='reference' for r in items),
          **{k:stats([r[k] for r in items])
             for k in ('rms64_mm','max64_mm','travel64_mm','bias_pp','abs_pp')},
          eligible=sum(r['gate_open'] for r in items),gate_differences=sum(r['gate_diff'] for r in items),
          cost_pairs_issued=len(issued),lower=sum(r['delta_cost']<0 for r in issued),
          higher=sum(r['delta_cost']>0 for r in issued),
          means={k:float(np.mean([r[k] for r in issued])) for k in ('delta_cost',*TERMS)}
                if issued else {})


def match(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            match(a[k],b[k])
    elif isinstance(a,float):
        np.testing.assert_allclose(a,float(b),atol=1e-9,rtol=1e-8)
    else:
        assert str(a)==str(b),(a,b)


def audit(evidence,raw=None,write=False):
    if write:
        assert raw
    keys = read(evidence/'freeze.json')['keys']
    report = read(evidence/'report.json')
    data = []
    for key in keys:
        case = Path('formal')/key/'C'
        data.extend(case_records(evidence/case,raw/case if raw else None,write))
    assert len(data)==report.get('planning',{}).get('issued',0)
    info = dict(all=summarize(data),
                cases={k:summarize([r for r in data if r['case']==k]) for k in keys},
                sweeps={k:summarize([r for r in data if (r['phase'] in REMOVE)==flag])
                        for k,flag in [('uncover',True),('cover',False)]},
                phases={k:summarize([r for r in data if r['phase']==k]) for k in STAGES})
    assert info['all']['fallback']==report.get('planning',{}).get('fallbacks',0)
    if write:
        dump(evidence/'one_step.json',info)
        table(evidence/'one_step.csv',data,fields=None if data else ['case','tick'])
    match(info,read(evidence/'one_step.json'))
    with (evidence/'one_step.csv').open(encoding='utf8') as f:
        records = list(csv.DictReader(f))
    for v,w in zip(data,records,strict=True):
        match(v,{k:x for k,x in w.items() if x!=''})
    print('ONE_STEP',len(data),'issued forecasts',sum(v['gate_diff'] for v in data),'release-gate differences')
    return info


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--evidence',type=Path,default=HERE/'evidence')
    p.add_argument('--raw',type=Path)
    p.add_argument('--write',action='store_true')
    args = p.parse_args()
    audit(args.evidence,args.raw,args.write)
