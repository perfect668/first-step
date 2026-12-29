"""Count only completed, prespecified, physical trials.

Run without simulation libraries. With --check compare the published tables to an
independent pass over the two JSON row files. Derived summaries and designation
of example IDs never change the scores, the sample or the thresholds.
"""
import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
from itertools import product
from collections import Counter,defaultdict

GROUPS=('G0','G1','G2','G3')
PAIRS=(('G1','G0'),('G2','G1'),('G3','G2'),('G3','G0'))
OBJECTIVES=('primary','strict','first_actual','second_actual','s1_reached','s2_reached','passed')
BINS=('gain','loss','both_pass','both_fail')
LABELS=('held','empty','reject')
def get(p):
    return json.loads(p.read_text(encoding='utf-8'))
def read_csv(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))

def encode_csv(data):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)),lineterminator='\n')
    w.writeheader()
    w.writerows(data)
    return f.getvalue()
def save(path,rows,check):
    val=encode_csv(rows)
    if check:
        assert path.read_text(encoding='utf-8')==val,path
    else:
        path.write_bytes(val.encode('utf-8'))

def qtile(xs,p):
    a=sorted(v for v in xs if v is not None and math.isfinite(v))
    if not a:return None
    k=(len(a)-1)*p
    f=k-int(k)
    return (1-f)*a[int(k)]+f*a[math.ceil(k)]
def identifiers(rr):
    return ' '.join(r['key'] for r in rr)
def verify_rows(keys,rr,cc):
    assert [r['key']+r['group'] for r in rr]==[k+g for k,g in product(keys,GROUPS)]
    contacts={(c['key'],c['group'],c['grasp']):c for c in cc}
    assert len(cc)==len(contacts)
    paired={(r['key'],r['group']):r for r in rr}
    for k in keys:
        for x in ('g1_tick','g1_edge','g1_actual_method','g1_actual_ids','g1_old','g1_old_ids','g1_insert_mm',
                  'g1_margin_mm','g1_abs_slot_mm','S0_tick','S0_pct','first_actual'):
            assert paired[k,'G2'][x]==paired[k,'G3'][x],(k,x)
    for r in rr:
        assert r['completed']==1 and r['mppi']==0 and not r['pushed']
        assert bool(r['passed'])==(r['failure']=='')
        assert r['S0_tick']==1440 and r['total_sim_s']==r['last_tick']/120
        for stage in ('S0','S1','S2'):
            if r[stage+'_tick'] is None:
                assert r[stage+'_safe'] is None and r[stage+'_pct'] is None
                continue
            value=r[stage+'_pct']
            ok=value<=20 if stage=='S1' else value>=90
            assert ok==bool(r[stage+'_target'])
            valid=ok and not r[stage+'_face'] and r[stage+'_stable'] and all(
                (r[stage+'_'+z+'_pct'] or 0)<=10 for z in ('other_calf','right_thigh','left_thigh','trunk'))
            assert bool(valid)==bool(r[stage+'_safe'])
        for n,tag in [(1,'first'),(2,'second')]:
            c=contacts.get((r['key'],r['group'],n))
            pref='g%d_'%n
            assert bool(c)==bool(r[tag+'_reached'])
            assert bool(c and c['actual_ids'])==bool(r[tag+'_actual'])
            if not c:continue
            assert r[pref+'tick']==c['tick'] and r[pref+'new']==c['new']
            assert bool(c['actual_ids'])==bool(c['actual']) and (c['old']=='held')==bool(c['old_ids'])
            assert c['new'] in (*LABELS,'incomplete') and (c['new']=='held')==bool(c['new_ids'])
            for rule in ('old','new'):
                assert bool(c[rule+'_exact'])==(bool(c['actual']) and c['actual_ids']==c[rule+'_ids']
                                              and c['actual_method']==c[rule+'_method'])
            if r['group']!='G3':
                assert c['old']==c['new'] and c['motion'] is None
            elif c['new']!='incomplete':
                assert c['motion'] in ('held','empty','insufficient') and c['probe_end']==c['tick']+60
            assert c['fp']==int(not c['actual'] and c['new']=='held')
            assert c['fn']==int(c['actual'] and c['new']=='empty')
            assert c['reject']==int(c['new']=='reject')
            if c['span']:
                want=min(c['insert_mm'],12-c['upper_mm'],2-c['abs_slot_mm'])
                assert abs(c['margin_mm']-want)<1e-7
        assert 0<=r['empty_calls']<=r['network']
        t,h=r['knee_tick'],r['first_finger']
        assert (t is not None)==bool(r['network'])
        clean=t is not None and (h is None or h>t)
        real,est=r['knee_actual'],r['knee_expected']
        if t is not None:
            assert real==r['g1_actual_ids'] and est==r['g1_new_ids']
        accepted=clean and bool(real) and bool(est)
        exact=accepted and len(real)==2 and real==est and r['g1_actual_method']=='linear_edge' and r['g1_new_exact']==1
        assert bool(r['primary'])==accepted and bool(r['strict'])==exact
        if r['passed']:
            assert all(r[x] for x in ('first_actual','second_actual','S0_safe','S1_safe','S2_safe'))
            assert r['releases']==2 and r['first_intersection'] is None

def make_pairs(keys,rr):
    by={(r['group'],r['key']):r for r in rr}
    out=[]
    for metric in OBJECTIVES:
        for new,old in PAIRS:
            sets=[[k for k in keys if by[new,k][metric]==a and by[old,k][metric]==b]
                  for a,b in ((1,0),(0,1),(1,1),(0,0))]
            assert sum(map(len,sets))==len(keys)
            out.append(dict(metric=metric,pair=new+'-'+old,**{k:len(x) for k,x in zip(BINS,sets)},
                       **{k+'_ids':' '.join(x) for k,x in zip(BINS,sets)}))
    return out

def stages(group,rows):
    def n(tag):return sum(r[tag] or 0 for r in rows)
    def count(test):return sum(int(bool(test(r))) for r in rows)
    return dict(group=group,planned=len(rows),completed=n('completed'),S0_safe=n('S0_safe'),
        reached_close1=n('first_reached'),first_actual=n('first_actual'),
        first_edge=count(lambda r:r['g1_actual_method']=='linear_edge'),
        first_vertex=count(lambda r:r['g1_actual_method']=='vertex'),first_exact=n('g1_new_exact'),
        first_fp=n('g1_fp'),first_fn=n('g1_fn'),first_reject=n('g1_reject'),
        reached_knee=count(lambda r:r['knee_tick'] is not None),
        held_at_knee=count(lambda r:r['knee_actual'] and r['knee_expected']),
        held_but_finger_hit=count(lambda r:r['knee_actual'] and r['knee_expected'] and not r['clean_to_knee']),
        primary=n('primary'),strict=n('strict'),network=n('network'),empty_calls=n('empty_calls'),
        episodes_with_empty_calls=count(lambda r:r['empty_calls']),
        released_1=count(lambda r:r['releases']>=1),S1_reached=n('s1_reached'),
        S1_stable=n('S1_stable'),S1_target=n('S1_target'),S1_safe=n('S1_safe'),
        rescanned=count(lambda r:r['rescan'] is not None),selected_second=count(lambda r:r['rescan']),
        reached_close2=n('second_reached'),second_actual=n('second_actual'),
        second_edge=count(lambda r:r['g2_actual_method']=='linear_edge'),
        second_vertex=count(lambda r:r['g2_actual_method']=='vertex'),second_exact=n('g2_new_exact'),
        second_fp=n('g2_fp'),second_fn=n('g2_fn'),second_reject=n('g2_reject'),
        released_2=count(lambda r:r['releases']==2),S2_reached=n('s2_reached'),
        S2_stable=n('S2_stable'),S2_target=n('S2_target'),S2_safe=n('S2_safe'),
        intersected=count(lambda r:r['first_intersection'] is not None),
        finger_hit=count(lambda r:r['first_finger'] is not None),
        penetration=n('penetration'),both_actual=count(lambda r:r['first_actual'] and r['second_actual']),
        primary_then_finger_hit=count(lambda r:r['primary'] and r['first_finger'] is not None),
        primary_then_S1_safe=count(lambda r:r['primary'] and r['S1_safe']),
        primary_then_second=count(lambda r:r['primary'] and r['second_actual']),
        passed=n('passed'))

def windows(g,grasp,cc):
    def n(tag):return sum(int(c[tag]) for c in cc)
    real=[c for c in cc if c['actual']]
    accepted=[c for c in cc if c['actual'] and c['new']=='held']
    span=[c for c in cc if c['span']]
    outside=[c for c in span if c['margin_mm']<0]
    depths=[min(c['actual_depth_mm']) for c in real]
    return dict(group=g,grasp=grasp,reached=len(cc),held=n('actual'),estimated=sum(c['new']=='held' for c in cc),
        tp=len(accepted),fp=n('fp'),fn=n('fn'),reject_true=sum(c['actual'] and c['reject'] for c in cc),
        reject_empty=sum(not c['actual'] and c['reject'] for c in cc),both_exact=n('new_exact'),
        selected_segment_bound=n('input_edge_bound'),exact_material_type=n('new_exact'),
        slot_spanned=len(span),min_insert_negative=sum(c['insert_mm']<0 for c in span),
        max_insert_over12=sum(c['upper_mm']>12 for c in span),normal_outside=sum(c['abs_slot_mm']>2 for c in span),
        outside_window=len(outside),inside_but_missed=sum(not c['actual'] and c['margin_mm']>=0 for c in span),
        actual_min_insert_mm_min=min(depths,default=None),actual_min_insert_mm_p50=qtile(depths,.50),
        actual_min_insert_mm_p95=qtile(depths,.95),actual_min_insert_below1mm=sum(v<1 for v in depths),
        **{tag+'_'+suffix:qtile([c[tag] for c in cc],q)
           for tag in ('insert_mm','abs_slot_mm','margin_mm','old_local_max_mm','new_local_max_mm')
           for suffix,q in (('p50',.5),('p95',.95))})

def window_breakdown(cc):
    """Describe the two measured sections of the commanded edge.

    This is independent of capture's search over all boundaries and of the
    fallback vertex. Record overlapping reasons together, count each close once.
    Neither try a different window nor infer the captured material from these flags.
    """
    by=defaultdict(list)
    for c in cc:
        if not c['span']:
            label='no_span'
            assert all(c[k] is None for k in ('insert_mm','upper_mm','abs_slot_mm','margin_mm'))
        else:
            low,high,off=c['insert_mm'],c['upper_mm'],c['abs_slot_mm']
            assert low<=high and 0<=off
            assert abs(min(low,12-high,2-off)-c['margin_mm'])<1.e-7
            flags=[name for name,fail in [('shallow',low<0),('deep',high>12),('offset',off>2)] if fail]
            label='+'.join(flags) or 'inside'
        by[c['group'],c['grasp'],label,c['actual_method']].append(c)
    for (g,grasp,label,observed),rows in sorted(by.items()):
        upper=[c['upper_mm'] for c in rows if c['span']]
        yield dict(group=g,grasp=grasp,selected_edge=label,actual_method=observed,
                   n=len(rows),n_input_edge_bound=sum(c['input_edge_bound'] for c in rows),
                   max_depth_mm=max(upper,default=None),ids=identifiers(rows))

def transition(cc,label):
    data=[]
    for s in (1,2,0):
        sub=[c for c in cc if s==0 or c['grasp']==s]
        for truth in (1,0):
            for initial in ('held','empty'):
                eligible=[c for c in sub if c['actual']==truth and c['old']==initial]
                for final in (*LABELS,'incomplete'):
                    rows=[c for c in eligible if c['new']==final]
                    data.append(dict(pool=label,grasp=s,actual=truth,old=initial,new=final,eligible=len(eligible),n=len(rows),
                        exact=sum(c['new_exact'] for c in rows),
                        closures=' '.join(c['key']+'/'+str(c['grasp']) for c in rows)))
    return data

def confusion(cc,g,s,rule):
    rows=[c for c in cc if c['group']==g and (s==0 or c['grasp']==s)]
    valid=[c for c in rows if c[rule] not in (None,'incomplete')]
    def num(a,b):return sum(c['actual']==a and c[rule]==b for c in valid)
    a=sum(c['actual'] for c in valid)
    b=len(valid)-a
    return dict(group=g,grasp=s,incomplete=len(rows)-len(valid),rule=rule,n=len(valid),positives=a,negatives=b,
        tp=num(1,'held'),tn=num(0,'empty'),fp=num(0,'held'),fn=num(1,'empty'),
        reject_positive=a-num(1,'held')-num(1,'empty'),reject_negative=b-num(0,'held')-num(0,'empty'),
        exact=sum(c[rule+'_exact'] for c in valid) if rule!='motion' else '')

def verify_confusion(root,cc):
    for r in read_csv(root/'confusion.csv'):
        d=confusion(cc,r['group'],int(r['grasp']),r['rule'])
        for k,v in d.items():assert str(v)==r[k],(r['group'],k,v,r[k])
        if r['rule']=='new':
            def t(a,b,c):return sum(x['actual']==a and x['old']==b and x['new']==c and x['group']==r['group']
                  and int(r['grasp']) in (0,x['grasp']) for x in cc)
            want=dict(fixed_fp=t(0,'held','empty'),rejected_fp=t(0,'held','reject'),fixed_fn=t(1,'empty','held'),
                      lost_tp=t(1,'held','empty'),rejected_tp=t(1,'held','reject'),added_fp=t(0,'empty','held'))
            for k,v in want.items():assert str(v)==r[k]

def choose(rr,cc,pairs):
    result=[]
    def put(label,keys):
        keys=list(dict.fromkeys(keys))
        result.append(dict(category=label,first=keys[0] if keys else None,count=len(keys),all_ids=' '.join(keys)))
    primary=[p for p in pairs if p['metric']=='primary']
    for region in ['gain','loss']:
        put(region,sorted(set(k for p in primary for k in p[region+'_ids'].split())))
    put('G0_empty_fp',[c['key'] for c in cc if c['group']=='G0' and c['grasp']==1 and c['fp']])
    put('G0_bound',[c['key'] for c in cc if c['group']=='G0' and c['grasp']==1 and c['actual']])
    put('G2_hit_before_handoff',[r['key'] for r in rr if r['group']=='G2' and r['first_actual']
        and r['knee_tick'] is not None and r['first_finger'] is not None and r['first_finger']<=r['knee_tick']])
    for p in primary:
        for region in ['gain','loss']:put(p['pair']+'_'+region,p[region+'_ids'].split())
    for key in ('fixed_fp','rejected_fp','fixed_fn','rejected_tp','lost_tp'):
        a,b,d={'fixed_fp':(0,'held','empty'),'rejected_fp':(0,'held','reject'),'fixed_fn':(1,'empty','held'),
               'rejected_tp':(1,'held','reject'),'lost_tp':(1,'held','empty')}[key]
        put('probe_'+key,[c['key'] for c in cc if c['group']=='G3' and (c['actual'],c['old'],c['new'])==(a,b,d)])
    for field in ('second_reached','second_actual','s2_reached','passed'):
        put(field,[r['key'] for r in rr if r[field]])
    return result

def clean_contacts(base,keys,rr,cc,out):
    """Additional descriptive cuts. These do not replace primary or M5."""
    path=base/'online/intersections.csv'
    hits=defaultdict(list)
    if path.exists():
        for r in read_csv(path):
            if int(r['finger_shell']):
                hits[r['key'],r['group']].append((int(r['start']),int(r['end'])))
    index={(r['key'],r['group'],r['grasp']):r for r in cc}
    entries={}
    for r in rr:
        key,g=r['key'],r['group']
        intervals=hits[key,g]
        assert min((a for a,b in intervals),default=None)==r['first_finger']
        for n,origin in [(1,1440),(2,r['S1_tick'])]:
            c=index.get((key,g,n))
            d=dict(key=key,group=g,grasp=n,reached=int(bool(c)),start=origin,close=c['tick'] if c else None,
                   actual=int(bool(c and c['actual'])),finger_to_close=None,finger_since_stage=None,
                   actual_clean_from_S0=0,actual_clean_in_stage=0,exact_clean_in_stage=0)
            if c:
                assert origin is not None and origin<=c['tick']
                overall=any(a<=c['tick'] for a,b in intervals)
                part=any(a<=c['tick'] and b>=origin for a,b in intervals)
                d.update(finger_to_close=int(overall),finger_since_stage=int(part),
                         actual_clean_from_S0=int(c['actual'] and not overall),
                         actual_clean_in_stage=int(c['actual'] and not part),
                         exact_clean_in_stage=int(c['new_exact'] and not part))
            entries[key,g,n]=d
            out['clean_closes'].append(d)
    metrics=('reached','actual','actual_clean_from_S0','actual_clean_in_stage','exact_clean_in_stage')
    for n in (1,2):
        for g in GROUPS:
            records=[v for (k,group,nr),v in entries.items() if group==g and nr==n]
            out['clean_counts'].append(dict(group=g,grasp=n,all_cases=len(records),
                **{m:sum(r[m] for r in records) for m in metrics}))
        for new,old in PAIRS:
            both=[k for k in keys if entries[k,new,n]['reached'] and entries[k,old,n]['reached']]
            for scope,ids in [('all',keys),('both_reached',both)]:
                for m in metrics:
                    hist=defaultdict(list)
                    for k in ids:
                        a=entries[k,old,n][m]
                        b=entries[k,new,n][m]
                        hist[('both_fail','gain','loss','both_pass')[2*a+b]].append(k)
                    out['clean_pairs'].append(dict(pair=new+'-'+old,grasp=n,scope=scope,n=len(ids),
                        metric=m,**{k:len(hist[k]) for k in BINS},**{k+'_ids':' '.join(hist[k]) for k in BINS}))

def after_handoff(base,rr,cc,seq,out):
    """Supplementary chronology among handoffs. A bad S0 remains a full failure.
    Only timestamped events are ordered. No new rule is applied to the score.
    """
    hits=defaultdict(list)
    path=base/'online/intersections.csv'
    if path.is_file():
        for h in read_csv(path):
            hits[h['key'],h['group']].append(h)
    for r in rr:
        if not r['primary']:continue
        key,g,t=r['key'],r['group'],r['knee_tick']
        events=[]
        def add(tick,label):
            assert tick is not None and tick>=t
            events.append((tick,len(events),label))
        for h in hits[key,g]:
            if int(h['end'])<t:continue
            # Existing intervals are retained even if starting before the handoff.
            phase=h['phase0'] if int(h['start'])>=t else 'preexisting'
            add(max(t,int(h['start'])),'intersection_'+phase)
        for name in ('S1','S2'):
            if r[name+'_tick'] is not None and not r[name+'_safe']:add(r[name+'_tick'],name+'_score')
        for v in cc:
            if v['key']==key and v['group']==g and v['grasp']==2:
                if not v['actual']:add(v['tick'],'miss_2')
                elif v['new']!='held':add(v['probe_end'] or v['tick'],v['new']+'_2')
        if r['stopped']:
            msg=r['stopped']
            reason=('selection_2' if 'no exposed' in msg else 'speed' if 'speed' in msg
                    else 'IK' if 'unreachable' in msg or 'IK' in msg else 'policy_stop')
            add(r['last_tick'],reason)
        if events:step,_,label=min(events)
        else:step,label=None,('passed' if r['passed'] else 'no_later_timed_event')
        out['after_handoff'].append(dict(key=key,group=g,S0_safe=r['S0_safe'],knee_tick=t,
            earliest_issue_overall=r['first_failure'],event=label,event_tick=step,
            seconds_after_handoff=(step-t)/120 if step is not None else None,passed=r['passed'],
            first_finger=r['first_finger'],first_finger_phase=seq[key,g]['finger_phase'],
            S1_reached=r['s1_reached'],S1_stable=r['S1_stable'],S1_target=r['S1_target'],S1_safe=r['S1_safe'],
            second_reached=r['second_reached'],second_actual=r['second_actual'],S2_safe=r['S2_safe']))
    for group in GROUPS:
        subset=[d for d in out['after_handoff'] if d['group']==group]
        count=Counter(x['event'] for x in subset)
        for label,n in count.most_common():
            sub=[d for d in subset if d['event']==label]
            out['after_handoff_groups'].append(dict(group=group,event=label,n=n,of_handoffs=len(subset),
                S0_not_safe=sum(not x['S0_safe'] for x in sub),ids=identifiers(sub)))

def checkpoints(rr,seq,out):
    """Nested descriptive counts. Leave the official primary and M5 totals alone."""
    for r in rr:
        k,g=r['key'],r['group']
        a=seq[k,g]
        issue=r['first_intersection']
        clean=lambda t:t is not None and (issue is None or issue>t)
        first_release=int(a['release1']) if a['release1'] else None
        second_release=int(a['release2']) if a['release2'] else None
        chain=dict(S0=int(r['S0_safe']),handoff=r['primary'] and clean(r['knee_tick']),
              release1=int(a['first_grip_actual_through_release']) and clean(first_release),
              S1_no_intersection=clean(r['S1_tick']),S1_score=r['S1_safe'],
              selected=r['rescan'],actual_regrasp=r['second_actual'] and clean(r['g2_tick']),
              held_regrasp=r['g2_new']=='held',release2=int(a['second_grip_actual_through_release']) and clean(second_release),
              S2_no_intersection=clean(r['S2_tick']),S2_score=r['S2_safe'],full_m5=r['passed'])
        item=dict(key=k,group=g)
        ok=True
        first_loss=''
        for name,value in chain.items():
            if ok and not value:first_loss=name
            ok=bool(ok and value)
            item[name]=int(ok)
        item['first_missing']=first_loss
        item['official_primary']=r['primary']
        item['official_M5']=r['passed']
        out['checkpoints'].append(item)
    for g in GROUPS:
        part=[x for x in out['checkpoints'] if x['group']==g]
        survivors=part
        for name in chain:
            lost=[x for x in survivors if not x[name]]
            n=len(survivors)
            survivors=[x for x in survivors if x[name]]
            out['progression'].append(dict(group=g,checkpoint=name,planned=len(part),eligible=n,
               remaining=len(survivors),lost=len(lost),remaining_ids=identifiers(survivors),lost_ids=identifiers(lost)))

def run(base,keys,check=False):
    rr=get(base/'episodes.json')
    cc=get(base/'closes.json')
    verify_rows(keys,rr,cc)
    for tab,records in [('episodes',rr),('closes',cc)]:
        published=read_csv(base/(tab+'.csv'))
        assert len(published)==len(records)
        for a,b in zip(published,records):
            for k,v in b.items():assert a[k]==('' if v is None else str(v)),(tab,a['key'],a['group'],k)
    verify_confusion(base,cc)
    pair=make_pairs(keys,rr)
    save(base/'pairs.csv',pair,True)
    out=defaultdict(list)
    seq={(v['key'],v['group']):v for v in read_csv(base/'online/sequence.csv')}
    assert len(seq)==len(rr)
    for g in GROUPS:
        part=[r for r in rr if r['group']==g]
        out['groups'].append(stages(g,part))
        for n in (1,2):out['windows'].append(windows(g,n,[c for c in cc if c['group']==g and c['grasp']==n]))
        for tag,sub in [('all',part),('primary',[r for r in part if r['primary']])]:
            causes=defaultdict(list)
            for r in sub:
                row=seq[r['key'],g]
                reason=r['first_failure']
                if reason=='intersection':reason+='_'+row['phase']
                causes[reason].append(r)
            for reason,rows in sorted(causes.items(),key=lambda x:(-len(x[1]),x[0])):
                out['failure_groups'].append(dict(group=g,scope=tag,reason=reason,n=len(rows),of=len(sub),ids=identifiers(rows)))
        for tag in ('primary','strict','first_actual','second_actual','passed'):
            out['ids'].append(dict(group=g,metric=tag,ids=identifiers([r for r in part if r[tag]])))
    out['window_breakdown']=list(window_breakdown(cc))
    out['transitions']=transition([c for c in cc if c['group']=='G3'],'new')
    for p in pair:
        # Exact two-sided sign test is descriptive. Pairs, not adjacent frames, are the units.
        a,b=p['gain'],p['loss']
        n=a+b
        pv=min(1.,2*sum(math.comb(n,i) for i in range(min(a,b)+1))/(2**n))
        out['differences'].append(dict(metric=p['metric'],pair=p['pair'],n=len(keys),gain=a,loss=b,
             net=a-b,delta_pp=100*(a-b)/len(keys),discordant=n,sign_p_two_sided=pv if n else None))
    out['cases']=choose(rr,cc,pair)
    clean_contacts(base,keys,rr,cc,out)
    after_handoff(base,rr,cc,seq,out)
    checkpoints(rr,seq,out)
    # No-intersection regrasp is separate from both primary and full success.
    head=next(x for x in out['clean_pairs'] if x['pair']=='G2-G1' and x['grasp']==2
              and x['scope']=='all' and x['metric']=='actual_clean_from_S0')
    for k in ('gain','loss'):
        ids=head[k+'_ids'].split()
        out['cases'].append(dict(category='head_clean_regrasp_'+k,first=ids[0] if ids else None,
                                 count=len(ids),all_ids=head[k+'_ids']))
    for name,rows in out.items():save(base/(name+'.csv'),rows,check)
    print('Checked',len(rr),'episodes,',len(cc),'closures,',len(pair),'contrasts')
    for x in out['groups']:
        print(x['group'],*(str(k)+'='+str(x[k]) for k in ('first_actual','primary','strict','empty_calls','reached_close2','second_actual','passed')))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dev',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--archive',type=Path,help='Path to the exported evidence folder')
    a=p.parse_args()
    root=a.archive if a.archive else Path(os.environ['Z'])
    base=root/('dev/gpilot/audit' if a.dev else 'summary')
    keys=['tr00'] if a.dev else [r['id'] for r in get(root/'placements.json')['rows']]
    assert a.dev or keys==['rgbd_%02d'%i for i in range(20)]
    run(base,keys,a.check)
