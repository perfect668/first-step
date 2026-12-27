"""Recalculate all headline counts and timing percentiles. Python stdlib only."""
from pathlib import Path
from collections import Counter
from statistics import mean
import argparse,math,json,csv,gzip

HERE=Path(__file__).resolve().parent
GROUPS='ABCD'
TESTS=('normal','disturb')
CRITERIA=('first','S1_target','S1_safe','rescan','second','S2_target','S2_safe','passed')
PAIRS=['D-C','B-A','C-A','D-B']
COLS=('gain','loss','both_pass','both_fail')

def readrows(p):
    opener=gzip.open if p.suffix=='.gz' else open
    with opener(p,'rt',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def percent(a,p):
    if not a:return None
    b=sorted(a)
    x=(len(b)-1)*p
    j=int(x)
    return b[j]+(b[min(j+1,len(b)-1)]-b[j])*(x-j)

def distribution(a):
    a=[float(v) for v in a if v is not None and v!='']
    assert all(math.isfinite(z) for z in a)
    return dict(n=len(a),mean=mean(a) if a else None,median=percent(a,.50),p95=percent(a,.95),
                maximum=max(a) if a else None)

def match(data):
    out=[]
    for test in TESTS:
        d={(x['key'],x['group']):x for x in data if x['test']==test}
        for k in sorted({u[0] for u in d}):
            for code in PAIRS:
                after,before=code[0],code[2]
                if (k,before) not in d or (k,after) not in d:continue
                a,b=d[k,before],d[k,after]
                order=int(a['passed'])*2+int(b['passed'])
                state=['both_fail','gain','loss','both_pass'][order]
                item=dict(test=test,key=k,pair=code,outcome=state,before=int(a['passed']),after=int(b['passed']),
                    before_net=int(a['network']),after_net=int(b['network']),before_mppi=int(a['mppi']),
                    after_mppi=int(b['mppi']),after_changed=int(b['corrected']),neither_net=int(not
                      (int(a['network'])+int(b['network']))),before_failure=a['first_reason'],after_failure=b['first_reason'])
                if code in ('D-C','B-A'):
                    assert a['through_first']==b['through_first']
                    assert bool(int(a['network']))==bool(int(b['network']))
                    assert a['first']==b['first'] and a['est_first']==b['est_first']
                    item['prefix_sha']=a['through_first']
                    item['through_tick']=int(a['through_tick'])
                    if item['neither_net']:assert state=='both_fail'
                out.append(item)
    return out

def pool(allrows,test,g):
    return [r for r in allrows if r['test']==test and r['group']==g]

def summary(folder,partial=False):
    d=readrows(folder/'episodes.csv')
    acts=readrows(folder/'actions.csv.gz')
    snaps=readrows(folder/'observations.csv.gz')
    grip=readrows(folder/'grips.csv')
    paired=match(d)
    if not partial:
        assert len(d)==160 and len(paired)==160
        for t in TESTS:
            for j in range(20):
                group=[a for a in d if a['key']==f'm9_{j:02d}' and a['test']==t]
                assert sorted(x['group'] for x in group)==list(GROUPS)
                assert len({x['initial'] for x in group})==1
    out={}
    for test in TESTS:
        report={}
        groups={}
        for g in GROUPS:
            eps=pool(d,test,g)
            if not eps:continue
            shots=pool(snaps,test,g)
            net=pool(acts,test,g)
            assert sum(int(x['observations']) for x in eps)==len(shots)
            assert sum(int(x['network']) for x in eps)==len(net)
            criteria={}
            for k in CRITERIA:
                reached=[int(r[k]) for r in eps if r[k]!='']
                ok=sum(reached)
                criteria[k]=dict(all=len(eps),reached=len(reached),success=ok,
                    all_rate=ok/len(eps),reached_rate=ok/len(reached) if reached else None)
            times={}
            for rows,keys in [(shots,['render_ms','vision_ms','vision_rpc_ms','geometry_ms','sensor_ms']),
                               (net,['network_ms','mppi_ms','ik_ms','wall_to_action_ms','cycle_ms','physics_rpc_ms']),
                               (eps,['unscored_s','post_s','sim_s','wall_s'])]:
                for k in keys:times[k]=distribution([x.get(k) for x in rows])
            err={k:distribution([r.get(k) for r in net]) for k in ('correction_mm','next_mm','next64_mm','frame_mm')}
            err['next_abs_calf_pp']=distribution([abs(float(z['next_pct'])-float(z['predicted_pct']))
                     for z in net if z.get('next_pct')])
            err.update({k:distribution([z[k] for z in shots]) for k in ('raw_mm','used_mm','raw64_mm','used64_mm')})
            active={k:sum(int(r[k])>0 for r in eps) for k in ('network','mppi','mppi_usable','corrected','fallback','fatal','solver_fails')}
            steps={k:sum(int(r[k]) for r in eps) for k in ('network','mppi','mppi_usable','issued','corrected','fallback','fatal','solver_fails')}
            stages=[r for r in eps if int(r['distinct_checks'])]
            ended=Counter(r['release_mode'] or 'stopped' for r in stages)
            starts=Counter()
            for row in eps:
                reason=row['first_reason']
                if not reason:continue
                if reason.startswith('unreachable'):reason='unreachable pose'
                if reason.startswith('('):reason=reason.split(',')[0].strip("('")
                starts[reason]+=1
            closings={}
            for n in [1,2]:
                gs=[r for r in pool(grip,test,g) if int(r['grasp'])==n]
                used=[r for r in gs if int(r['found'])]
                closed=[r for r in gs if r.get('actual','')!='']
                stats=Counter('tp' if int(r['actual']) and int(r['estimated']) else
                              'fp' if int(r['estimated']) else 'fn' if int(r['actual']) else 'tn'
                              for r in closed)
                closings[str(n)]=dict(scanned=len(gs),selected=len(used),closed=len(closed),
                     blocked_truth=sum(int(r['blocked_on_truth']) for r in used),
                     entry_hit=sum(int(r['during_entry_hit']) for r in used),
                     matrix={k:stats[k] for k in ['tp','fp','tn','fn']},
                     errors={k:distribution([r[k] for r in closed]) for k in
                             ['close_mid_mm','close_normal_deg','depth_error_mm','normal_error_mm']})
            groups[g]=dict(stages=criteria,epochs=active,steps=steps,errors=err,time=times,
                       closures=closings,check_windows=len(stages),releases=dict(ended),
                       first_reported_reason=dict(starts),
                       actual_held_queries=sum(int(r['held']) for r in net),
                       hits=sum(int(r['hit_pairs'])>0 for r in eps),
                       unstable=sum(any(r[k+'_stable']=='0' for k in ['S0','S1','S2']) for r in eps))
        report['groups']=groups
        report['pairs']={}
        for code in PAIRS:
            cases=[r for r in paired if r['test']==test and r['pair']==code]
            report['pairs'][code]=dict(n=len(cases),neither=sum(x['neither_net'] for x in cases),
                **{k:[x['key'] for x in cases if x['outcome']==k] for k in COLS})
        out[test]=report
    if (folder/'impact.csv').is_file():
        p=readrows(folder/'impact.csv')
        if not partial:assert len(p)==80
        values={}
        for g in GROUPS:
            subs=[r for r in p if r['group']==g]
            yes=[r for r in subs if int(r['applied'])]
            values[g]=dict(total=len(subs),applied=len(yes),full=sum(int(r['finished']) for r in yes),
                  no_effective_pinch=sum(r['status']=='no_actual_pinch' for r in subs),
                  stopped=sum(r['status']=='stopped_before_progress' for r in subs),
                  gain=[r['key'] for r in yes if int(r['change'])==1],loss=[r['key'] for r in yes if int(r['change'])==-1],
                  censored=sum(int(r['above_at_cut']) for r in yes),
                  delta={k:distribution([r.get(k) for r in yes]) for k in
                    ['hem_extra_z_mm','hem_error_at_end_mm','peak_hem_mm','mean_mesh_mm','held_gt10_s',
                     'longest_gt10_s','fraction_gt10','integrated_hem_mm_s','peak_hand_mm','mae_calf_pp','S1_delta_pp','S2_delta_pp','extra_pred_mm']})
        out['impact']=values
    return out,paired

def console(s):
    for k in TESTS:
        print(k,'           A/B truth, C/D RGB, B/D MPPI')
        print('group   grasp   S1   found   regrasp   S2   pass   entered MPPI')
        for group,r in s[k]['groups'].items():
            print(group,*(r['stages'][m]['success'] for m in ['first','S1_target','rescan','second','S2_target','passed']),
                  r['epochs']['mppi'],sep='       ')
        print('pair     n    gain   loss   both_pass   both_fail   neither_entered')
        for code,c in s[k]['pairs'].items():
            print(code,c['n'],*(len(c[j]) for j in COLS),c['neither'],sep='      ')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',nargs='?',type=Path,default=HERE/'evidence')
    p.add_argument('--partial',action='store_true')
    p.add_argument('--json',action='store_true')
    opt=p.parse_args()
    result,pairs=summary(opt.folder,opt.partial)
    if not opt.partial:
        assert result==json.loads((opt.folder/'summary.json').read_text(encoding='utf8'))
        stored=readrows(opt.folder/'pairs.csv')
        assert len(stored)==len(pairs)
        for a,b in zip(stored,pairs):assert {k:v for k,v in a.items() if v}=={k:str(v) for k,v in b.items() if str(v)}
    if opt.json:print(json.dumps(result,indent=2))
    else:console(result)
