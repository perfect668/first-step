"""Portable checks of training-only static diagnostics and measured grasp depth in A/B/C."""
from pathlib import Path
import csv,argparse
import numpy as np
from common7 import HERE,root,read,load,table,dump,sha


def csvrows(p):
    with p.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def intended(events,n,t,T,q):
    """Geometry of the intended edge, including missed attempts.

    A negative signed depth means the edge was outside the fingertips. It is
    not a measurement of contact. Selection and actual capture may differ.
    """
    if n==1:
        chosen = next(v['selected'] for v in events if v['event']=='scan')
        edge = [chosen,chosen+31]
    else:
        chosen = next(v['selected']['i'] for v in events if v['event']=='rescan')
        edge = [chosen,chosen+1]
    a,b = (q[edge].astype(float)-T[:3,3])@T[:3,:3]*1000.
    spans = min(a[0],b[0])<=-8 and max(a[0],b[0])>=8
    info = dict(intended_ids=' '.join(map(str,edge)),spans_both=bool(spans))
    if spans:
        path = (np.array([-8.,0.,8.])-a[0])/(b[0]-a[0])
        line = a+path[:,None]*(b-a)
        depth = -line[:,2]
        margin = min(depth.min(),12.-depth.max(),2.-np.max(abs(line[:,1])))
        info.update(intended_minus_mm=depth[0],intended_center_mm=depth[1],
                    intended_plus_mm=depth[2],intended_margin_mm=margin)
    if n==1:
        aim = [e for e in events if e['event']=='aim' and e['tick']<=t][-1]
        sample = aim['measurement']
        assert sample['i']==chosen
        p = np.array(sample['p'])
        end = q[edge].astype(float).mean(0)
        goal = np.array(aim['goal'])[:3,3]
        axis = T[:3,2]*1000.
        inset = (goal-p)@axis
        shift = (end-p)@axis
        drift = (T[:3,3]-goal)@axis
        final = (T[:3,3]-end)@axis
        np.testing.assert_allclose(inset-shift+drift,final,atol=1.e-9,rtol=0)
        np.testing.assert_allclose(-(a[2]+b[2])*.5,final,atol=1.e-9,rtol=0)
        info.update(aim_tick=aim['tick'],elapsed_ms=1000*(t-aim['tick'])/120,
                    aim_inset_mm=inset,edge_advance_mm=shift,
                    tool_residual_mm=drift,edge_midpoint_mm=final)
    return info


def measurements(e):
    out = []
    for key in read(e/'freeze.json')['keys']:
        for group in 'ABC':
            p = e/'formal'/key/group
            events = read(p/'events.json')
            local = read(p/'local.json')
            contact = load(p/'contacts.npz')
            closes = [a for a in events if a['event']=='close']
            for n,event in enumerate(closes,1):
                t,ids = event['tick'],event['ids']
                T = np.array(event['T'])
                rec = dict(case=key,group=group,grasp=n,tick=t,ids=' '.join(map(str,ids)),
                           method=event['method'],held=bool(ids),gap_mm=event['width_m']*1000)
                assert abs(rec['gap_mm']-4)<1.e-6
                j, = np.flatnonzero(contact['tick']==t)
                rec.update(intended(events,n,t,T,contact['q'][j]))
                if n==2:
                    check = read(p/'capture.json')[-1]
                    assert check['tick']==t and check['spans_both']==rec['spans_both']
                    if rec['spans_both']:
                        np.testing.assert_allclose(check['margin_mm'],rec['intended_margin_mm'],atol=1.e-6)
                if ids:
                    xyz = contact['q'][j,ids].astype(float)
                    local_xyz = (xyz-T[:3,3])@T[:3,:3]
                    np.testing.assert_allclose(local_xyz,event['local_m'],atol=2.e-7,rtol=0)
                    phases = 'S'+str(n)+'_'
                    rec.update(local_peak=local[phases+'local_peak'],local_p99=local[phases+'local_p99'],
                               peak_tick=local[phases+'peak_tick'],released=(phases+'release') in local)
                    if event['method']=='linear_edge':
                        assert len(ids)==2
                        a,b = local_xyz*1.e3
                        ratio = (np.array([-8.,0.,8.])-a[0])/(b[0]-a[0])
                        assert np.all((ratio>=0)&(ratio<=1))
                        line = a+ratio[:,None]*(b-a)
                        np.testing.assert_allclose(line[[0,2]],np.array(event['samples_m'])*1000,atol=2.e-4,rtol=0)
                        depth = -line[:,2]
                        margin = min(depth.min(),12.-depth.max(),2.-np.max(abs(line[:,1])))
                        rec.update(min_depth_mm=depth.min(),center_depth_mm=depth[1],
                                   max_depth_mm=depth.max(),edge_span_mm=np.linalg.norm(a-b),margin_mm=margin)
                        assert margin>=-2.e-4
                    else:
                        assert event['method']=='vertex' and len(ids)==1
                        rec['vertex_depth_mm'] = -local_xyz[0,2]*1000
                out.append(rec)
    return out


def stats(rows):
    groups = {}
    for n in (1,2):
        for group in ['A','B','C','all']:
            part = [r for r in rows if r['grasp']==n and (group=='all' or r['group']==group)]
            d = dict(closes=len(part),captured=sum(bool(r['held']) for r in part),
                     linear=sum(r['method']=='linear_edge' for r in part))
            for k in ('min_depth_mm','center_depth_mm','margin_mm','local_peak','local_p99'):
                v = [r[k] for r in part if k in r]
                if v:
                    d[k] = dict(zip(('min','median','p95','max'),np.percentile(v,[0,50,95,100]).tolist()))
            groups[str(n)+'_'+group] = d
    return groups


def development(review,rawhash=None):
    p = review/'development'
    train = read(review/'dataset.json')['train']
    meta = read(p/'insertion.json')
    assert set(meta['sources'])==set(train)
    if rawhash:
        for key,items in meta['sources'].items():
            for name,h in items.items():
                assert rawhash[f'teacher/{key}/{name}']==h
    for wall in meta['geometry'].values():
        assert abs(wall['tip_mm'])<.001
        assert abs(abs(wall['plane_min_mm'][1])-2)<.001
    data = csvrows(p/'insertion.csv')
    labels = {(r['case'],r['grasp'],r['tick']) for r in data}
    assert len(data)==meta['records']==len(labels)*len(meta['offsets_mm'])
    assert {r[0] for r in labels}<=set(train)
    for group,key,fields in [('insertion',['offset_mm'],['linear','original_linear','same_edge','blanket',
                      'manikin','support','sweep_collision','screened','identical_screened']),
                  ('alignment',['blend','depth_mm'],['held_edge','shell','manikin','support','clear','ik','feasible_pose'])]:
        lines = csvrows(p/(group+'.csv'))
        summary = csvrows(p/(group+'_summary.csv'))
        columns = ['grasp']+key
        def mode(r):
            return tuple(r[k] for k in columns)
        seen = set()
        cases = {}
        for r in lines:
            id0 = (r['case'],r['grasp'],r['tick'])
            assert id0 in labels and (id0,mode(r)) not in seen
            seen.add((id0,mode(r)))
            cases.setdefault(mode(r),[]).append(r)
            if group=='alignment':
                assert (r['clear']=='True')==(r['held_edge']=='True' and not r['sweep'])
                assert (r['ik']!='')==(r['clear']=='True')
                assert (r['feasible_pose']=='True')==(r['ik']=='True' and not r['closure_intersection'])
            elif r['offset_mm']=='0.0':
                assert r['recorded']==r['capture'] and r['recorded_ids']==r['bound']
        assert set(cases)=={mode(r) for r in summary}
        for r in summary:
            samples = cases[mode(r)]
            assert len(samples)==int(r['closures'])==sum(t[1]==r['grasp'] for t in labels)
            for field in fields:
                assert int(r[field])==sum(x[field]=='True' for x in samples)
            if group=='alignment':
                np.testing.assert_allclose(float(r['angle_median']),np.median([float(x['angle_deg']) for x in samples]))
            else:
                for field in ('min_z_mm','margin_mm'):
                    v = [float(x[field]) for x in samples if x[field]]
                    if v:
                        np.testing.assert_allclose([float(r[field+'_'+k]) for k in ('min','p05','median','p95','max')],
                                                   np.percentile(v,[0,5,50,95,100]))
    raw = load(p/'pinch.npz')
    closed = [v for v in read(p/'tr00/events.json') if v['event']=='close']
    for i,row in enumerate(read(p/'pinch.json')):
        n,j = divmod(i,3)
        a = closed[n]
        T = raw[f'g{n+1}_{j}_T']
        x = (np.array(a['world_m'])-T[:3,3])@T[:3,:3]*1000
        b,c = x
        mark = b-b[0]/(c[0]-b[0])*(c-b)
        np.testing.assert_allclose(raw[f'g{n+1}_{j}_bound'],[-mark[2],mark[1]],atol=1.e-6)
        np.testing.assert_allclose(row['center_mm'],-mark[2])
        if j==0:
            np.testing.assert_allclose(T,a['T'])
        elif j==1:
            expected = np.array(a['T'])
            expected[:3,3] += .002*expected[:3,2]
            np.testing.assert_allclose(T,expected)
        else:
            np.testing.assert_allclose(x.mean(0),[0.,0.,-1.],atol=1.e-6)
    print('STATIC_CLOSURES',len(labels),'training only',flush=True)


def contacts(e,write):
    """Exact runs of intersecting mesh pairs. Split by phase or interruption."""
    fields = ('case','group','robot_link','object_link','start','end','ticks',
              'phase','nearest_close','delta_from_close_ticks')
    rows = []
    for key in read(e/'freeze.json')['keys']:
        for g in 'ABC':
            p = e/'formal'/key/g
            z = load(p/'intersections.npz')
            audit = read(p/'audit.json')
            bad = z['first_face']>=0
            assert bad.shape==(audit['frames'],audit['pairs'])
            hit = np.flatnonzero(bad.any(0))
            assert len(hit)==len(audit['hits'])
            if not len(hit):
                continue
            motion = load(p/'motion.npz')
            equal = np.testing.assert_array_equal
            equal(z['tick'],motion['tick'])
            closes = [a['tick'] for a in read(p/'events.json') if a['event']=='close']
            for k,listed in zip(hit,audit['hits'],strict=True):
                robot,part = z['pairs'][k].tolist()
                ts = np.flatnonzero(bad[:,k])
                ticks = z['tick'][ts]
                phases = motion['phase'][ts]
                assert [robot,part]==listed['links']
                assert (int(ticks[0]),int(ticks[-1]),len(ts))==(
                    listed['start'],listed['end'],listed['ticks'])
                assert {str(x):int((phases==x).sum()) for x in np.unique(phases)}==listed['phases']
                breaks = np.flatnonzero((np.diff(ticks)!=1)|(phases[1:]!=phases[:-1]))+1
                for block in np.split(ts,breaks):
                    i,j = block[0],block[-1]
                    x,y = int(z['tick'][i]),int(z['tick'][j])
                    near = min(range(len(closes)),key=lambda k:abs(closes[k]-x)) if closes else None
                    rows.append(dict(case=key,group=g,robot_link=robot,object_link=part,
                        start=x,end=y,ticks=y-x+1,phase=str(motion['phase'][i]),
                        nearest_close=near+1 if closes else '',
                        delta_from_close_ticks=x-closes[near] if closes else ''))
    rows.sort(key=lambda r:(r['case'],r['group'],r['start'],r['robot_link'],r['object_link']))
    if write:
        table(e/'intersection_spans.csv',rows,fields)
    assert csvrows(e/'intersection_spans.csv')==[{k:str(v) for k,v in r.items()} for r in rows]
    print('INTERSECTION_SPANS',len(rows),'contiguous pair and phase blocks',flush=True)


def audit(evidence,rawhash=None,write=False):
    development(evidence,rawhash)
    contacts(evidence,write)
    records = measurements(evidence)
    report = stats(records)
    if write:
        table(evidence/'grasp_depth.csv',records)
        dump(evidence/'grasp_depth.json',report)
    else:
        stored = csvrows(evidence/'grasp_depth.csv')
        assert len(stored)==len(records)
        for a,b in zip(stored,records):
            for k,x in b.items():
                if isinstance(x,(np.floating,float)):
                    np.testing.assert_allclose(float(a[k]),x,atol=1.e-6)
                else:
                    assert a[k]==str(x)
            assert all(not a[k] for k in set(a)-set(b))
        totals = read(evidence/'grasp_depth.json')
        for key,row in report.items():
            for field,x in row.items():
                if isinstance(x,dict):
                    for z,n in x.items():
                        np.testing.assert_allclose(totals[key][field][z],n,atol=1.e-6)
                else:
                    assert totals[key][field]==x
    print('FORMAL_CLOSURES',len(records),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--evidence',type=Path)
    parser.add_argument('--write',action='store_true')
    parser.add_argument('--development',action='store_true')
    a = parser.parse_args()
    e = a.evidence or (root()/'bundle/m7/evidence' if a.write or a.development else HERE/'evidence')
    if a.development:
        development(e)
    else:
        audit(e,write=a.write)
