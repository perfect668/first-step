"""Descriptive analysis on finished archives only. No actions or alternative trials.
This module is not importable by the run protocol. It does not select parameters.
"""
import argparse
from pathlib import Path
from collections import Counter,defaultdict
from types import SimpleNamespace
import numpy as np
from common9 import Z,read,load,digest,sha,nominal,dump,table
from evaluate93 import FINGERS,select
from bench93 import contact,edge_metrics
from regrasp import search
from functools import lru_cache

@lru_cache(1)
def setup():return nominal()

def inspect_scan(p,r,ev,f,e,buf):
    def key(q):return int(q['i']),float(q['angle'])
    case=dict(key=r['key'],group=r['group'])
    scan=select(ev,'rescan')
    if not scan:
        assert r['rescan'] is None
        return
    assert len(scan)==1
    x=scan[0]
    t=x['tick']
    i=(t-1440)//5
    j=np.searchsorted(e['tick'],t)
    assert f['tick'][i]==e['tick'][j]==r['S1_tick']==t
    cfg,mesh=setup()
    def shortlist(q):
        # Bare geometric search only. Neither guard nor IK is simulated for truth.
        a=SimpleNamespace(q=q,env=SimpleNamespace(mesh=mesh),cfg=cfg)
        return [key(h) for h in search(a)]
    chosen=key(x['selected']) if x['selected'] else None
    candidates=x['candidates']
    guess=[key(a) for a in candidates]
    truth=shortlist(f['q'][i])
    assert guess==shortlist(e['used'][j]) and len(set(guess))==len(guess)
    shared=set(guess)&set(truth)
    assessed=[z for z in candidates if 'blocked' in z or 'rejected' in z]
    active=[z for z in assessed if z.get('blocked')]
    obstacles=Counter(b for z in active for a,b in z['blocked'])
    rejected=Counter(z['rejected'] for z in assessed if 'rejected' in z)
    if chosen:
        reason='selected'
    elif not guess:reason='no_candidate'
    elif len(active)==len(guess):
        reason='all_blocked_by_manikin' if all(any(b=='manikin' for a,b in z['blocked']) for z in active) else 'all_blocked'
    elif len(active)+sum(rejected.values())==len(guess):reason='unblocked_rejected'
    else:reason='other'
    buf['rescan'].append(dict(**case,tick=t,n_est=len(guess),n_reference=len(truth),matching=len(shared),
        distinct_edges=len(set(i for i,a in guess)),reference_edges=len(set(i for i,a in truth)),tested=len(assessed),
        blocked=len(active),blocked_manikin=sum(any(b=='manikin' for a,b in z['blocked']) for z in active),
        rejected_elbow=rejected['near straight elbow'],rejected_ik_speed=rejected['IK or speed'],
        reason=reason,selected=chosen,selected_in_reference=int(chosen in truth) if chosen else None,
        selected_segment_in_reference=int(chosen[0] in [i for i,a in truth]) if chosen else None,
        est=guess,reference=truth,obstacle_pairs=dict(obstacles)))

def examine(p,r,cl,buf):
    case=dict(key=r['key'],group=r['group'])
    assert r['proof']==sha(p/'complete.json')
    ev=read(p/'observer.json')
    f=load(p/'frames.npz')
    mo=load(p/'motion.npz')
    e=load(p/'estimate.npz')
    act=read(p/'events.json')
    obs=select(ev,'observation')
    scan=select(ev,'scan')
    inspect_scan(p,r,ev,f,e,buf)
    matches=load(p/'intersections.npz')
    fields=matches['pairs']
    hit=matches['first_face']>=0
    hand_cols=[i for i,k in enumerate(fields) if 'shell' in k and any(q in FINGERS for q in k)]
    hit_hand=hit[:,hand_cols].any(1)
    assert len(hand_cols)==4 and int(hit_hand.sum())==r['finger_ticks']
    np.testing.assert_array_equal(matches['tick'],mo['tick'])
    def current(t):
        if t is None:return None
        idx=t-1440
        assert mo['tick'][idx]==t
        return str(mo['phase'][idx])
    def links(t):
        if t is None:return None
        idx=t-1440
        return ' | '.join('+'.join(fields[j]) for j in np.flatnonzero(hit[idx]))
    rel=select(act,'release')
    checked=[x for x in select(ev,'verified_close')]
    for c in cl:
        s,t=c['grasp'],c['tick']
        pick=select(ev,'scan' if s==1 else 'rescan')[0]
        indices=[int(np.searchsorted(e['tick'],val)) for val in (pick['tick'],t)]
        assert e['tick'][indices[0]]==pick['tick'] and e['tick'][indices[1]]==t
        labels=[('scan',indices[0]),('track',indices[1]-1),('close',indices[1])]
        T=e['tip'][indices[1]]
        for step,j in labels:
            ids=np.array(c['edge'],dtype=int)
            z=int(e['tick'][j])
            if step=='track':assert z==t-(10 if s==1 else 5)
            v=(z-1440)//5
            assert f['tick'][v]==obs[j]['tick']==z and not obs[j]['grip']['ids']
            d=e['diag'][j][ids]
            tr=f['q'][v]
            help_fields=dict(zip(['top_plane','head_plane','top_rgb','head_rgb','conflict','rejected'],
                                 [float(x) for x in d.mean(0)]))
            for version in ('raw','fused','used'):
                q=e[version][j]
                k=edge_metrics(q,tr,ids,T)
                gap=contact(q,ids,T)
                if version=='used' and step=='close':
                    for name,val in k.items():np.testing.assert_allclose(val,c[name],atol=1.e-6)
                buf['target'].append(dict(**case,grasp=s,tick=z,axes_tick=t,step=step,version=version,
                        actual=c['actual'],edge=ids.tolist(),**k,insert_est=gap.get('min_mm'),
                        margin_est=gap.get('margin_mm'),**help_fields))
    for x in checked:
        c=cl[x['grasp']-1]
        assert x['tick']==c['probe_end']
        band=(mo['tick']>x['start'])&(mo['tick']<=x['end'])
        rows=dict(**case,grasp=c['grasp'],actual=c['actual'],old=c['old'],motion=x['motion'],new=x['label'],
            reason=x['reason'],actual_ids=c['actual_ids'],chosen=x['ids'],exact=c['new_exact'],start=x['start'],end=x['end'],
            ticks=int(band.sum()),finger_ticks=int(hit_hand[band].sum()),any_intersection=int(hit[band].any()),
            old_would_stop=int(c['old']=='empty'),extra_ticks=60*int(c['old']=='empty'),
            actual_offset_max_mm=c['new_local_max_mm'],predicted_offset_residual_mm=x.get('offset_error_mm'),
            lift_support=x.get('lift_support'),candidate_ids=sorted({tuple(a['ids']) for a in x['proposals'] if a['ids']}),
            **{view+'_'+k:x['motion_details'][view].get(k) for view in ('top','head')
               for k in ('status','frames','rise','dz','bg','slope','corr','ratio','flow_frames','transport')})
        assert int(band.sum())==60 and len(x['series'])==12
        buf['probes'].append(rows)
        buf['probe_traces'].append(dict(**case,snapshot=x))
    # Preserve every continuous collision span, including the later part of a repeated link pair.
    for j,k in enumerate(fields):
        idx=np.flatnonzero(hit[:,j])
        if not len(idx):continue
        groups=np.split(idx,1+np.flatnonzero(np.diff(idx)>1))
        for loc in groups:
            a,b=loc[0],loc[-1]
            buf['intersections'].append(dict(**case,a=str(k[0]),b=str(k[1]),finger_shell=int(j in hand_cols),
                start=int(mo['tick'][a]),end=int(mo['tick'][b]),n=int(len(loc)),phase0=str(mo['phase'][a]),
                phase1=str(mo['phase'][b]),first_face=int(matches['first_face'][a,j])))
    origin=r['knee_tick']
    times=np.asarray([x['tick'] for x in read(p/'timing.json')],int)
    fingers=r['first_finger']
    after=mo['tick']>origin if origin is not None else np.zeros_like(hit_hand)
    hit_after=np.flatnonzero(hit_hand & after)
    count=mo['count']
    assert not len(times) or int((count[times-1440]==0).sum())==r['empty_calls']
    row=dict(**case,first_failure=r['first_failure'],failure_tick=r['failure_tick'],failure_phase=current(r['failure_tick']),
        first_intersection=r['first_intersection'],phase=current(r['first_intersection']),links=links(r['first_intersection']),
        first_finger=fingers,finger_phase=current(fingers),finger_links=links(fingers),
        first_hand_after_knee=int(mo['tick'][hit_after[0]]) if len(hit_after) else None,primary=r['primary'],
        before_knee=int(fingers is not None and origin is not None and fingers<=origin),
        after_knee=int(bool(len(hit_after))),first_scan=scan[0]['selected'] if scan else None,
        selected_tick=scan[0]['tick'] if scan else None,knee_tick=origin,
        releases=len(rel),release1=rel[0]['tick'] if rel else None,release2=rel[1]['tick'] if len(rel)>1 else None,
        S1=r['S1_tick'],rescan=r['rescan'],reclose=r['g2_tick'],S2=r['S2_tick'],
        first_grip_actual_through_release=int(bool(rel and rel[0]['ids'])),
        second_grip_actual_through_release=int(bool(len(rel)>1 and rel[1]['ids'])),
        net_calls=len(times),empty_calls=r['empty_calls'],last_tick=r['last_tick'],stopped=r['stopped'])
    buf['sequence'].append(row)
    # Per-observation errors along the actual trajectory, including locked observations.
    idx=(e['tick']-1440)//5
    material={'all':slice(None),'near':slice(0,1891,31),'foot':slice(1860,1891)}
    for name in ('raw','fused','used'):
        errors=np.linalg.norm(e[name].astype('d')-f['q'][idx].astype('d'),axis=2)*1e3
        parts={k:errors[:,m].mean(1) for k,m in material.items()}
        for i,x in enumerate(obs):
            buf['frames'].append(dict(**case,version=name,tick=x['tick'],phase=x['context'],
                pending=int(x['pending']),estimated_hold=int(bool(x['grip']['ids'])),actual_hold=int(f['count'][idx[i]]>0),
                **{k:float(a[i]) for k,a in parts.items()}))

def stats(a):
    p50,p95=np.quantile(a,[.50,.95])
    return dict(n=len(a),median=float(p50),p95=float(p95),mean=float(np.mean(a)))

def aggregate(buf):
    for tab,axes,metrics in [
        ('target',['group','grasp','step','version'],['midpoint','tangent','normal','approach','angle',
             'height','normal_abs','approach_abs','height_abs','endpoint']),
        ('frames',['group','version','estimated_hold'],['all','near','foot'])]:
        bins=defaultdict(list)
        for r in buf[tab]:
            ident=tuple(r[k] for k in axes)
            bins[ident].append(r)
            if tab=='frames':bins[ident[:-1]+('all',)].append(r)
        for key,x in bins.items():
            for m in metrics:
                buf[tab+'_stats'].append(dict(**dict(zip(axes,key)),metric=m,**stats([v[m] for v in x])))

def main(dev=False):
    base=Z/('dev/gpilot' if dev else 'formal')
    dest=base/'audit' if dev else Z/'summary'
    episodes=read(dest/'episodes.json')
    closes=read(dest/'closes.json')
    assert len(episodes)==(4 if dev else 80)
    buf=defaultdict(list)
    for r in episodes:
        p=base/r['key']/r['group']
        cl=[x for x in closes if (x['key'],x['group'])==(r['key'],r['group'])]
        examine(p,r,cl,buf)
        print(r['key'],r['group'],len(cl),flush=True)
    aggregate(buf)
    out=dest/'online'
    out.mkdir(parents=True,exist_ok=True)
    for k,v in buf.items():
        if not v:continue
        if k=='probe_traces':dump(out/(k+'.json'),v)
        else:table(out/(k+'.csv'),v)
    dump(out/'info.json',dict(source=sha(__file__),episodes=len(episodes),closes=len(closes),
        counts={k:len(v) for k,v in buf.items()}))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dev',action='store_true')
    main(p.parse_args().dev)
