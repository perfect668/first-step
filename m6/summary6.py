"""Per-case outcomes. Startup is a property of the blanket, not a controller failure."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
from lock6 import read,keep
from paired import NAMES,MODES

PROTECTED = ('other_calf','right_thigh','left_thigh','trunk')
PERIOD = 1000/24
TIME = ('total_ms','path_ms','sync_ms','sim_ms','score_ms','kin_ms','feedback_ms','other_ms')


def csvfile(p,rows,fields=None):
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with p.open('w',encoding='utf-8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def arrays(p):
    with np.load(p,allow_pickle=False) as f:
        return {k:f[k] for k in f}


def timing(rows):
    if not rows:
        return dict(decisions=0)
    report = dict(decisions=len(rows))
    for k in TIME:
        a = np.array([r[k] for r in rows])
        for field,v in zip(('median','p95'),np.percentile(a,[50,95])):
            report[k+'_'+field] = float(v)
    report['within_period'] = sum(r['total_ms']<=PERIOD for r in rows)
    return report


def patch(mesh,ids):
    t = mesh['faces']
    t = t[np.isin(t,ids).any(1)]
    edges = np.unique(np.sort(np.r_[t[:,[0,1]],t[:,[1,2]],t[:,[0,2]]],1),axis=0)
    a,b = edges.T
    z = mesh['rest'].astype(float)
    return edges,np.linalg.norm(z[a]-z[b],axis=1)


def stretch(q,mesh,ids):
    edges,rest = patch(mesh,ids)
    ratio = np.linalg.norm(q[:,edges[:,0]].astype(float)-q[:,edges[:,1]],axis=2)/rest
    return edges, ratio


def local_measurements(folder):
    raw = np.load(folder/'raw.npz')
    mesh = arrays(folder/'mesh.npz')
    e = read(folder/'events.json')
    closed = [x for x in e if x['event']=='close']
    released = [x for x in e if x['event']=='release']
    samples = np.load(folder/'coverage.npz')['count']
    q = raw['q']
    ticks = raw['tick']
    gap = read(folder/'config.json')['face_end_x']
    cutoff = q[:,:,0].min(1)
    face = np.zeros(len(q),np.int32)
    if np.any(cutoff<=gap):
        from score import regions,Rays
        import os
        rays = Rays(Path(os.environ['M5_LIB'])/'vertical.so')
        roi = regions(read(folder/'config.json'))['face']
        face[cutoff<=gap] = rays.project(q[cutoff<=gap],mesh['faces'],roi)[0]
    trace = dict(tick=ticks,min_x=cutoff,face=face)
    info = dict(face_max=int(face.max()),face_min_x_m=float(cutoff.min()))
    for k,c in enumerate(closed):
        key = 'S'+str(k+1)
        ids = c['ids']
        info[key+'_ids'] = ' '.join(map(str,ids))
        if not ids:
            continue
        start = int(c['tick'])
        end = int(released[k]['tick']) if k<len(released) else int(ticks[-1])
        sl = slice(start-1440,end-1439)
        edges,r = stretch(q[sl],mesh,ids)
        info[key+'_close'] = start
        info[key+'_local_peak'] = float(r.max())
        info[key+'_local_p99'] = float(np.percentile(r,99))
        info[key+'_max_spatial_p99'] = float(np.percentile(r,99,axis=1).max())
        info[key+'_peak_tick'] = int(ticks[sl][np.unravel_index(r.argmax(),r.shape)[0]])
        trace[key+'_edges'],trace[key+'_ratio'],trace[key+'_tick'] = edges,r,ticks[sl]
        if k<len(released):
            info[key+'_release'] = end
            for dt,lab in ((0,'at_release'),(20,'after20'),(25,'after25')):
                if end-1440+dt<len(samples):
                    info[key+'_'+lab] = int(samples[end-1440+dt])/9400.
    return info,trace


def decision_stats(dec):
    k = dec['weight'].shape[1]
    shift = np.linalg.norm(dec['proposed']-dec['prior'],axis=1)*1.e3
    executed = ~dec['failed']
    valid = dec['error'][:,:k]==0
    change = executed&(shift>1.e-4)
    stats = dict(sampled=int(valid.size),valid=int(valid.sum()),valid_rate=float(valid.mean()),
                 fallback_attempts=int(np.count_nonzero(dec['reason']!='')),
                 fallbacks=int(np.sum(executed&(dec['reason']!=''))),changed=int(change.sum()),
                 changed_threshold_mm=.0001,failures=int(np.count_nonzero(~executed)))
    if executed.any():
        stats.update(mean_change_mm=float(shift[executed].mean()),
                     median_change_mm=float(np.median(shift[executed])),
                     p95_change_mm=float(np.percentile(shift[executed],95)),
                     max_change_mm=float(np.max(shift[executed])))
    for code,key in enumerate(('valid','ik','speed','solver','nonfinite','collision','limit')):
        stats['candidates_'+key] = int((dec['error'][:,:k]==code).sum())
    return stats


def outcome(folder,case,shift,mode):
    result,states,scores,audit,events = [read(folder/(f+'.json')) for f in ('result','states','scores','audit','events')]
    started = states['S0']['stable']
    r = dict(case=case,y_mm=shift,group=mode,started=started,
             status='startup_timeout' if not started else ('pass' if result['passed'] else 'failure'),
             reason='M4 S0 settling timeout' if not started else ' | '.join(result['reasons']),
             last=result['last'],pinches=sum(bool(x) for x in result['closed']),releases=result['released'],
             joint_speed_ratio=audit['ratio_max'],hit_pairs=len(audit['hits']),
             hit_steps=int(np.any(np.load(folder/'intersections.npz')['first_face']>=0,axis=1).sum()),
             rescan=next((v['selected']['i'] for v in events if v['event']=='rescan' and v['selected']),None))
    losses = []
    for key,st in states.items():
        a = scores[key]['right_calf']
        r[key] = a['fraction']
        r[key+'_tick'] = st['tick']
        r[key+'_stable'] = st['stable']
        r[key+'_p95_mm'] = a.get('p95_mm')
        r[key+'_median_mm'] = a.get('median_mm')
        r[key+'_face'] = scores[key]['face']['covered']
        if key=='S0':
            continue
        z = []
        for reg in PROTECTED:
            value = scores[key][reg]['exposed']
            r[key+'_'+reg] = value
            if value is not None:
                losses.append((value,key,reg))
                z.append(value)
        r[key+'_max_loss'] = max(z,default=None)
    if losses:
        r['max_loss'],r['at_stage'],r['at_region'] = max(losses)
        r['loss_stages'] = '+'.join(k for k in ('S1','S2') if k in states)
    info,trace = local_measurements(folder)
    r.update(info)
    r.update(timing(read(folder/'timing.json')))
    if (folder/'decisions.npz').exists():
        r.update(decision_stats(arrays(folder/'decisions.npz')))
    return r,trace


def paired(rows,root):
    pairs = []
    metrics = ['S0','S1','S2','max_loss','S1_max_loss','S2_max_loss',
               'S0_p95_mm','S1_p95_mm','S2_p95_mm','face_max','total_ms_median','total_ms_p95']
    for key in ('S1','S2'):
        metrics += [key+'_'+col for col in (*PROTECTED,'local_peak','local_p99','at_release','after25')]
    for shift,name in NAMES.items():
        p = read(root/name/'pair.json')
        a,b = [r for r in rows if r['case']==name]
        row = dict(case=name,y_mm=shift,same_S0=p['same'],comparable=p['comparable'],
                   A=a['status'],B=b['status'],both_pass=a['status']==b['status']=='pass')
        for k in metrics:
            x,y = a.get(k),b.get(k)
            row['A_'+k],row['B_'+k] = x,y
            ok = p['comparable'] and x is not None and y is not None
            if k=='max_loss':
                # Only difference full-cycle maxima with the same two settled endpoints.
                ok = ok and all(w.get(s+'_stable') for s in ('S1','S2') for w in (a,b))
            if k.startswith(('S1','S2')) and not k.endswith(('_peak','_p99','_at_release','_after25')):
                ok = ok and a.get(k[:2]+'_stable') and b.get(k[:2]+'_stable')
            row['B_minus_A_'+k] = y-x if ok else None
        pairs.append(row)
    return pairs
