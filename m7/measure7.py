"""Outcome extraction. Missing states stay absent. Units: ratios, ticks, metres and ms."""
from collections import Counter
import numpy as np
from common7 import read,load,PROTECT,STAGES,REMOVE,params


def stats(a):
    x = np.array([v for v in a if v is not None],float)
    if not x.size:
        return dict(n=0)
    assert np.isfinite(x).all()
    return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),
                p95=float(np.percentile(x,95)),max=float(x.max()))


def times(rows):
    if not rows:
        return dict(n=0)
    fields = ['total_ms','forward_ms','reference_ms','candidate_ms','mix_ms','command_ms',
              'feedback_ms','other_ms']
    mat = np.array([[r[k] for k in fields] for r in rows])
    np.testing.assert_allclose(mat[:,0],mat[:,1:].sum(1),atol=1.e-7,rtol=0.)
    return dict(n=len(rows),in_24hz=int(np.sum(mat[:,0]<=1000/24)),
                **{k:stats(col) for k,col in zip(fields,mat.T)})


def outcomes(folder,teacher=None):
    cond,result,states,score,events,local,geom,audit = [
        read(folder/(n+'.json')) for n in
        ('condition','result','states','scores','events','local','support','audit')]
    scene = cond['scene']
    reason = result['reasons']
    caps = read(folder/'capture.json')
    grip = result['closed']
    rel = [e for e in events if e['event']=='release']
    rescan = next((e for e in events if e['event']=='rescan'),None)
    selected = rescan and rescan['selected']
    hit = load(folder/'intersections.npz')
    steps = hit['tick'][(hit['first_face']>=0).any(1)]
    assert bool(len(steps))==bool(audit['hits'])
    inside = sum(r['inside_frames'] for r in geom.values())
    stops = [e for e in events if e['event']=='stopped']
    stop = stops[0]['reason'] if stops else ''
    noselection = ('no feasible near edge' in reason or 'no exposed foot edge' in reason)
    miss = any(not x for x in grip)
    no_start = not states['S0']['stable']
    timeout = any(not v['stable'] for v in states.values())
    ik = bool(stop and not (noselection or miss or no_start or
               any(k in stop for k in ('collision','solver','nonfinite','speed','limit','range'))))
    row = dict(case=scene['id'],group=cond['group'],split=scene['split'],x_mm=scene['x_mm'],
               y_mm=scene['y_mm'],yaw_deg=scene['yaw_deg'],S0_stable=not no_start,
               initialized=not no_start and score['S0']['right_calf']['fraction']>=.9
                         and not score['S0']['face']['covered'],
               first_grab=bool(grip and grip[0]),rescanned=rescan is not None,
               found=bool(selected),edge=selected['i'] if selected else None,
               closed2=len(grip)>1,grabbed2=bool(len(grip)>1 and grip[1]),
               span2=caps[-1]['spans_both'] if caps else None,
               margin_mm=caps[-1].get('margin_mm') if caps else None,
               method2=caps[-1]['capture'] if caps else None,
               pinches=sum(bool(v) for v in grip),released=len(rel),
               effective=len(rel)==2 and all(grip),
               passed=result['passed'],last=result['last'],reasons=' | '.join(reason),
               no_grasp=noselection,no_regrasp='no exposed foot edge' in reason,
               empty=miss,empty2='empty second pinch' in reason,
               collision=bool(len(steps) or inside),collision_ticks=len(steps),
               collision_pairs=len(audit['hits']),penetration_part_ticks=inside,timeout=timeout,
               timeout_s0=no_start,ik_failure=ik,speed_or_limit=any(v in stop for v in ('speed','range','limit')),
               prediction_refused='infeasible' in stop,stop=stop or None,
               speed_ratio=audit['ratio_max'],max_fk_m=audit['command_xyz_m'],**local)
    failures = []
    if len(steps):
        failures.append((int(steps[0]),'robot_collision'))
    if inside:
        a = load(folder/'support_checks.npz')
        flags = np.any([v[:,2]>0 for k,v in a.items() if k!='tick'],axis=0)
        failures.append((int(a['tick'][flags][0]),'static_penetration'))
    for i,stage in enumerate(('S0','S1','S2')):
        if stage not in states:
            continue
        check = states[stage]
        rows = score[stage]
        val = rows['right_calf']['fraction']
        row[stage] = val
        row[stage+'_stable'] = check['stable']
        row[stage+'_tick'] = check['tick']
        row[stage+'_wait_ticks'] = check['wait_ticks']
        row[stage+'_head_points'] = rows['face']['covered']
        row[stage+'_gap_p95_mm'] = rows['right_calf'].get('p95_mm')
        lost = []
        for reg in PROTECT:
            x = rows[reg]['exposed']
            row[stage+'_'+reg] = x
            if x is not None:
                lost.append(x)
        row[stage+'_max_loss'] = max(lost,default=None)
        ok = val<=.20 if i==1 else val>=.90
        good = ok and all(v<=.10 for v in lost) and not rows['face']['covered']
        row[stage+'_ok'] = bool(check['stable'] and good)
        if not check['stable']:
            failures.append((check['tick'],stage+'_timeout'))
        elif not good:
            code = 'coverage' if not ok else ('face' if rows['face']['covered'] else 'exposure')
            failures.append((check['tick'],stage+'_'+code))
    if stop and not no_start:
        reason_id = ('no_regrasp' if row['no_regrasp'] else 'no_grasp' if noselection else
                     'empty2' if row['empty2'] else 'empty1' if miss else
                     'predicted_infeasible' if row['prediction_refused'] else
                     'speed_or_limit' if row['speed_or_limit'] else 'ik' if ik else 'stopped')
        failures.append((stops[0]['tick'],reason_id))
    row['uncovered'] = row.get('S1_ok',False)
    row['recovered'] = row.get('S2_ok')
    assert len(rel)==result['released']
    assert row['passed']==bool(row['initialized'] and row['effective'] and
        row['uncovered'] and row['recovered'] and not row['collision'] and not stop)
    assert row['passed']==(not failures)
    if failures:
        tick,code = sorted(failures,key=lambda r:r[0])[0]
        with np.load(folder/'motion.npz',allow_pickle=False) as m:
            phase = str(m['phase'][tick-1440])
        if code=='no_regrasp':
            phase = 'rescan'
        elif code in ('predicted_infeasible','ik','speed_or_limit'):
            errors = [r for r in read(folder/'timing.json') if 'error' in r]
            if errors:
                phase = errors[0]['phase']
        row.update(first_tick=tick,first_failure=code,first_phase=phase)
    if teacher is not None:
        reference = [e for e in read(teacher/'events.json') if e['event']=='release']
    for i,e in enumerate(rel):
        name = 'S'+str(i+1)+'_release_'
        pos = np.array(e['T'])[:3,3]
        row.update({name+c:float(v) for c,v in zip('xyz',pos)})
        if teacher is not None and i<len(reference):
            delta = pos-np.array(reference[i]['T'])[:3,3]
            row[name+'offset_mm'] = float(np.linalg.norm(delta)*1000)
    timing = times(read(folder/'timing.json'))
    row['decisions'] = timing['n']
    if timing['n']:
        for k in ('total','forward','reference','candidate','mix'):
            for name in ('median','p95'):
                row[k+'_'+name+'_ms'] = timing[k+'_ms'][name]
    return row


def counts(rows):
    name = ['initialized','first_grab','uncovered','found','closed2','grabbed2','effective','recovered',
            'passed','no_grasp','no_regrasp','empty','empty2','collision','timeout','timeout_s0',
            'ik_failure','speed_or_limit','prediction_refused']
    info = {k:sum(bool(r.get(k)) for r in rows) for k in name}
    info.update(attempts=len(rows),S2_recorded=sum('S2' in r for r in rows),
              S1_recorded=sum('S1' in r for r in rows),
              first_failures=dict(Counter(r['first_failure'] for r in rows if not r['passed'])))
    for k in ('S1','S2','S1_release_offset_mm','S2_release_offset_mm','margin_mm',
              'S1_local_peak','S2_local_peak','S1_at_release','S2_at_release'):
        info[k] = stats([r.get(k) for r in rows])
    return info


def mppi(dec):
    good = ~dec['fatal']
    d = np.linalg.norm(dec['issued']-dec['ref_action'][:,0],axis=1)*1000.
    ref,mix = dec['cost'][:,-2:].T
    paired = np.isfinite(ref)&np.isfinite(mix)
    fallback = dec['reason']!=''
    valid = dec['error'][:,:8]==0
    got = dec['error'][:,:8]!=7
    moved = good&(d>1.e-4)
    return dict(n=len(good),changed=int(moved.sum()),threshold_mm=.0001,
        issued=int(good.sum()),fatal=int((~good).sum()),change_mm=stats(d[good]),
        fallback_attempts=int(fallback.sum()),fallbacks=int((fallback&good).sum()),
        reasons=dict(Counter(dec['reason'][fallback].tolist())),attempted=int(got.sum()),
        valid=int(valid.sum()),comparable=int(paired.sum()),worse=int((paired&(mix>ref)).sum()),
        worse_applied=int((paired&moved&(mix>ref)).sum()),
        same=int((paired&(mix==ref)).sum()),better=int((paired&(mix<ref)).sum()),
        unavailable=int((~paired).sum()),mixed_release=int(dec['unbind'][:,-1].sum()),
        ref_release=int(dec['unbind'][:,-2].sum()),active=int(dec['ref_active'].sum()))
