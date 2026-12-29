"""Read-only scoring after M5 has completed. No estimator imports this module."""
from pathlib import Path
import numpy as np
import argparse,json,time
from common9 import Z,load,read,dump,sha,table,digest,PROTECT
from progress9 import basic
from bench93 import edge_pair,contact,edge_metrics
from diagnostic93 import compare,confusion
from verify_grip93 import propose
from fuse93 import SETTINGS
from common9 import nominal
from functools import lru_cache

GROUPS=('G0','G1','G2','G3')
PAIRS=(('G0','G1'),('G1','G2'),('G2','G3'),('G0','G3'))
FINGERS={s+'_gripper_link'+str(i) for s in 'LR' for i in (1,2)}
def string(v):return ' '.join(str(v).split())
def select(events,k):return [x for x in events if x['event']==k]
@lru_cache(1)
def mesh():return nominal()[1]

def first_index(mask,ticks):
    j=np.flatnonzero(mask)
    return int(ticks[j[0]]) if len(j) else None

def collision(p):
    z=load(p/'intersections.npz')
    a=read(p/'audit.json')
    t=z['tick']
    assert t[0]==1440 and np.all(np.diff(t)==1)
    ids=[j for j,pair in enumerate(z['pairs']) if 'shell' in pair and any(k in FINGERS for k in pair)]
    assert len(ids)==4
    fingers=(z['first_face'][:,ids]>=0).any(1)
    any_hit=(z['first_face']>=0).any(1)
    f=first_index(fingers,t)
    h=first_index(any_hit,t)
    assert h==min((x['start'] for x in a['hits']),default=None)
    assert f==min((x['start'] for x in a['hits'] if 'shell' in x['links'] and FINGERS.intersection(x['links'])),default=None)
    return dict(first_intersection=h,first_finger=f,intersection_ticks=int(any_hit.sum()),finger_ticks=int(fingers.sum()),
             speed_ratio=a['ratio_max'],joint_margin_rad=a['margin_rad'])

def contact_row(p,g,r,ob,ev,frames,est):
    group=p.name
    truth=select(ev,'close')[g-1]
    t=truth['tick']
    close=select(ob,'estimated_close')[g-1]
    assert close['tick']==t
    trial=next((e for e in select(ob,'verified_close') if e['grasp']==g),None)
    s=select(ob,'scan' if g==1 else 'rescan')[0]['selected']
    k=s if g==1 else s['i']
    ids=edge_pair(k,g)
    i=(t-1440)//5
    j=int(np.searchsorted(est['tick'],t))
    T=frames['tip'][i]
    assert frames['tick'][i]==est['tick'][j]==t
    np.testing.assert_array_equal(T,est['tip'][j])
    for q,record in [(frames['q'][i],truth),(est['used'][j],close)]:
        v,res=propose(q,T,mesh())
        assert v.ids.tolist()==record['ids'] and res['method']==record['method']
    actual=bool(truth['ids'])
    old='held' if close['ids'] else 'empty'
    final=trial if trial is not None else close
    if group=='G3':
        label=trial['label'] if trial else 'incomplete'
    else:
        assert not trial
        label=old
    if trial:
        assert trial['start']==t and trial['end']==trial['tick']==t+5*SETTINGS['probe']['commands']
        assert trial['original']==close['ids']
        assert all(x['tick']==t+5*(k+1) for k,x in enumerate(trial['series']))
        lift='lift_edge' if g==1 else 'free_fold'
        span=(frames['tick']>t)&(frames['tick']<=trial['end'])
        assert (frames['phase'][span]==lift).all()
        obs=[x for x in select(ob,'observation') if t<x['tick']<=trial['end']]
        assert len(obs)==trial['steps'] and all(x['pending'] and not x['grip']['ids'] for x in obs)
    f=contact(frames['q'][i],ids,T)
    x=contact(est['used'][j],ids,T)
    exact0,e0=compare(truth,close)
    exact1,e1=compare(truth,final)
    row=dict(pool='new',key=p.parent.name,group=group,grasp=g,tick=t,edge=ids.tolist(),
        actual=int(actual),actual_method=truth['method'],actual_ids=truth['ids'],
        old=old,old_method=close['method'],old_ids=close['ids'],old_exact=int(exact0),old_local_max_mm=e0,
        new=label,new_method=final['method'] if label!='incomplete' else None,new_ids=final['ids'] if label!='incomplete' else None,
        new_exact=int(exact1 and label=='held'),new_local_max_mm=e1 if label=='held' else None,
        motion=trial['motion'] if trial else None,reason=trial['reason'] if trial else None,
        step_count=trial['steps'] if trial else None,probe_end=trial['end'] if trial else None,
        rise_mm=trial['series'][-1]['rise'] if trial else None,
        fp=int(not actual and label=='held'),fn=int(actual and label=='empty'),reject=int(label=='reject'),
        old_fp=int(not actual and old=='held'),old_fn=int(actual and old=='empty'),
        input_edge_bound=int(truth['ids']==ids.tolist()),span=f['span'],insert_mm=f.get('min_mm'),upper_mm=f.get('max_mm'),
        abs_slot_mm=f.get('offset_mm'),margin_mm=f.get('margin_mm'),short_mm=max(0.,-f['min_mm']) if f['span'] else None,
        est_insert_mm=x.get('min_mm'),est_margin_mm=x.get('margin_mm'),
        actual_depth_mm=(-1e3*np.asarray(truth['samples_m'])[:,2]).tolist() if actual else [],
        **edge_metrics(est['used'][j],frames['q'][i],ids,T))
    return row

def fail_stage(row,closes,events,frames):
    # Chronological diagnostic, separate from the unmodified list of M5 failures.
    issues=[]
    def add(t,tag):issues.append((t,len(issues),tag))
    for name in ['S0','S1','S2']:
        if row[name+'_tick'] is not None and not row[name+'_safe']:
            add(row[name+'_tick'],name+'_score')
    if row['first_intersection'] is not None:add(row['first_intersection'],'intersection')
    for c in closes:
        k=str(c['grasp'])
        if not c['actual']:add(c['tick'],'miss_'+k)
        elif c['new']!='held':add(c['probe_end'] or c['tick'],c['new']+'_'+k)
    if select(events,'stopped'):
        s=select(events,'stopped')[0]
        if 'no exposed' in s['reason']:why='selection_2'
        elif 'no feasible' in s['reason']:why='selection_1'
        elif 'speed' in s['reason']:why='speed'
        elif 'unreachable' in s['reason'] or 'IK' in s['reason']:why='IK'
        else:why='policy_stop'
        add(s['tick'],why)
    if not issues:return ('passed' if row['passed'] else 'other_M5'),None
    t,_,tag=min(issues)
    return tag,t

def score(p):
    rec=read(p/'complete.json')
    row=basic(p)
    assert row['mppi']==0 and not row['pushed']
    row.update(**collision(p))
    ev,ob=[read(p/f) for f in ('events.json','observer.json')]
    frames=load(p/'frames.npz')
    est=load(p/'estimate.npz')
    net=read(p/'timing.json')
    reason=select(ev,'stopped')
    assert len(select(ev,'reset'))==1
    assert len(select(ev,'close'))==len(select(ob,'estimated_close'))<=2
    closes=[contact_row(p,i+1,row,ob,ev,frames,est) for i,_ in enumerate(select(ev,'close'))]
    all_obs={e['tick']:e for e in select(ob,'observation')}
    assert len(all_obs)==len(est['tick'])==len(set(est['tick'])) and list(all_obs)==est['tick'].tolist()
    first=next((x for x in net if x['phase']=='to_knee'),None)
    t=first['tick'] if first else None
    if t is not None:
        assert net[0] is first and first['cursor']==0
        i=(t-1440)//5
        assert frames['tick'][i]==t
        real=frames['ids'][i,:frames['count'][i]].tolist()
        predicted=all_obs[t]['grip']['ids']
        assert real==closes[0]['actual_ids'] and predicted==closes[0]['new_ids']
    else:real=predicted=None
    clean=t is not None and (row['first_finger'] is None or row['first_finger']>t)
    hand=int(bool(real) and bool(predicted) and clean)
    strict=int(hand and len(real)==2 and closes[0]['new_exact']==1 and closes[0]['actual_method']=='linear_edge')
    empty=0
    for e in net:
        tick=e['tick']
        assert all_obs[tick]['grip']['ids'] and frames['tick'][(tick-1440)//5]==tick
        empty+=int(not frames['count'][(tick-1440)//5])
    row.update(primary=hand,strict=strict,knee_tick=t,knee_expected=predicted,knee_actual=real,clean_to_knee=int(clean),
        empty_calls=empty,first_reached=int(bool(closes)),second_reached=int(len(closes)==2),
        first_actual=int(bool(row['first'])),second_actual=int(bool(row['second'])),s1_reached=int(row['S1_tick'] is not None),
        s2_reached=int(row['S2_tick'] is not None),stopped=string(reason[0]['reason']) if reason else '',
        total_sim_s=row['last_tick']/120,decision_frames=len(est['tick']),proof=sha(p/'complete.json'))
    for g in (1,2):
        pref='g'+str(g)+'_'
        c=closes[g-1] if len(closes)>=g else {}
        for name in ['tick','edge','actual_method','actual_ids','input_edge_bound','insert_mm','margin_mm','abs_slot_mm',
                     'old','old_ids','new','new_ids','motion','new_exact','reason','fp','fn','reject']:
            row[pref+name]=c.get(name)
    row['first_failure'],row['failure_tick']=fail_stage(row,closes,ev,frames)
    assert row['passed']==int(not rec['result']['reasons'])
    return row,closes

def pairs(rr):
    out=[]
    by={(x['key'],x['group']):x for x in rr}
    for metric in ('primary','strict','first_actual','second_actual','s1_reached','s2_reached','passed'):
        for old,new in PAIRS:
            bins={k:[] for k in ('gain','loss','both_pass','both_fail')}
            for key in sorted({x['key'] for x in rr}):
                a,b=by[(key,old)][metric],by[(key,new)][metric]
                bins[('both_fail','gain','loss','both_pass')[2*int(a)+int(b)]].append(key)
            out.append(dict(metric=metric,pair=f'{new}-{old}',**{k:len(v) for k,v in bins.items()},
                       **{k+'_ids':' '.join(v) for k,v in bins.items()}))
    return out

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--dev')
    args=a.parse_args()
    if args.dev:
        paths=sorted((Z/'dev'/args.dev).glob('*/*/complete.json'))
        dest=Z/'dev'/args.dev/'audit'
    else:
        assert (Z/'freeze.json').exists()
        paths=[Z/'formal'/s['id']/g/'complete.json' for s in read(Z/'placements.json')['rows'] for g in GROUPS]
        assert len(paths)==80 and all(p.is_file() for p in paths)
        dest=Z/'summary'
    dest.mkdir(exist_ok=True,parents=True)
    rr=[];cc=[];matrix=[]
    assert paths
    for path in paths:
        r,c=score(path.parent)
        rr.append(r);cc.extend(c)
        print(r['key'],r['group'],r['primary'],r['strict'],r['first_failure'],r['passed'],flush=True)
    table(dest/'episodes.csv',rr)
    table(dest/'closes.csv',cc)
    dump(dest/'episodes.json',rr)
    dump(dest/'closes.json',cc)
    for group in GROUPS:
        for grasp in [1,2,0]:
            sub=[c for c in cc if c['group']==group and (not grasp or c['grasp']==grasp)]
            for rule in (['old','motion','new'] if group=='G3' else ['old','new']):
                valid=[c for c in sub if c[rule] not in (None,'incomplete')]
                matrix.append(dict(group=group,grasp=grasp,incomplete=len(sub)-len(valid),**confusion(valid,rule)))
    table(dest/'confusion.csv',matrix)
    if len(rr)==4*len({r['key'] for r in rr}):table(dest/'pairs.csv',pairs(rr))
if __name__=='__main__':main()
