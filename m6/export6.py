"""Export complete formal pairs, developer pilots and post-hoc diagnostics separately."""
from pathlib import Path
import argparse
import shutil
import numpy as np
from lock6 import read,keep,sha,verify
from summary6 import (PROTECTED,NAMES,MODES,TIME,arrays,csvfile,outcome,paired,timing)
from math import isfinite

KEEP = ('config.json','events.json','states.json','scores.json','result.json','audit.json',
        'windows.npz','coverage.npz','intersections.npz','support.json','support_checks.npz',
        'strain.json','strain.npz','condition.json','timing.json')
STEPS = ('to_knee','turn','place','spread','to_foot','drape')


def cp(a,b,names):
    b.mkdir(exist_ok=True,parents=True)
    for name in names:
        (b/name).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(a/name,b/name)


def data_files(src,dst,shared,trace):
    cp(src,dst,KEEP)
    masks = arrays(src/'masks.npz')
    common = {k:masks.pop(k) for k in list(masks) if k.endswith('_xyz') or k=='faces'}
    if not shared:
        shared.update(common)
    for k,a in common.items():
        np.testing.assert_array_equal(shared[k],a)
    np.savez_compressed(dst/'masks.npz',**masks)
    mesh = arrays(src/'mesh.npz')
    np.savez_compressed(dst/'mesh.npz',**mesh)
    events = read(src/'events.json')
    ticks = {e['tick'] for e in events if e['event'] in ('scan','close','release','rescan','state')}
    raw = np.load(src/'raw.npz')
    motion = {k:raw[k] for k in raw.files if k not in ('q','v')}
    np.savez_compressed(dst/'motion.npz',**motion)
    # Initial velocity and S0 posture are checked even on a rejected start.
    q = raw['q']
    for e in events:
        if e['event']=='release':
            ticks.update(e['tick']+dt for dt in (20,25) if e['tick']+dt<=motion['tick'][-1])
    ticks = np.array(sorted(ticks))
    np.savez_compressed(dst/'contacts.npz',tick=ticks,q=q[ticks-1440],v0=raw['v'][0])
    for key in ('S1','S2'):
        if key+'_edges' in trace:
            ids = np.unique(trace[key+'_edges'])
            trace[key+'_ids'] = ids
            trace[key+'_xyz'] = q[trace[key+'_tick']-1440][:,ids]
    np.savez_compressed(dst/'local.npz',**trace)
    if not read(src/'states.json')['S0']['stable']:
        hist = arrays(src/'settling0.npz')
        extent = np.linalg.norm(np.ptp(hist['q'],axis=0),axis=1)
        i = int(extent.argmax())
        np.savez_compressed(dst/'timeout.npz',material=i,tick=np.arange(1380,1441),xyz=hist['q'][:,i])
    return motion


def vector(row,name,v):
    for k,u in zip('xyz',v):
        row[name+'_'+k+'_m'] = float(u) if isfinite(u) else None


def executed(src,dst,m):
    # Include the untouched approach, closure, withdrawal and settling, as well
    # as the six active stages. CSV rows use the same 5-tick grid as the film.
    if len(m['tick'])==1:
        return
    assert (len(m['tick'])-1)%5==0
    coverage = np.load(src/'coverage.npz')['count']
    timing = {t['tick']:t for t in read(src/'timing.json')}
    samples = []
    for i in range(0,len(m['tick'])-1,5):
        t = int(m['tick'][i])
        j = i+5
        measured = timing.get(t)
        row = dict(tick=t,end=t+5,phase=m['phase'][j],decision=measured is not None,
                   total_ms=measured['total_ms'] if measured else None,
                   start_covered=coverage[i],end_covered=coverage[j],gap_m=m['gap'][j],
                   held=' '.join(str(x) for x in m['ids'][j] if x>=0))
        vector(row,'start',m['tip'][i,:3,3])
        vector(row,'end',m['tip'][j,:3,3])
        vector(row,'achieved',m['tip'][j,:3,3]-m['tip'][i,:3,3])
        row.update({('torso_'+str(k+1) if k<4 else 'right_'+str(k-3)):v
                    for k,v in enumerate(m['j'][j])})
        samples.append(row)
    csvfile(dst/'executed.csv',samples)


def sample_q(src,dst,d):
    q = np.load(src/'predicted_q.npy',mmap_mode='r')
    # Fixed rule for the independent CPU recheck, regardless of the outcome.
    # One first available noisy sample per half and both forecasts beside each release.
    ids = []
    for stages in (STEPS[:3],STEPS[3:]):
        rows = np.flatnonzero(np.isin(d['stage'],stages))
        if not len(rows):
            continue
        for i in rows:
            valid = np.flatnonzero(d['error'][i,:-2]==0)
            if len(valid):
                ids.append((i,valid[0],4))
                break
        for k in (q.shape[1]-2,q.shape[1]-1):
            i = rows[-1]
            if d['ok'][i,k,-1]:
                ids.append((i,k,4))
    if ids:
        values = np.stack([q[key] for key in ids])
        np.savez_compressed(dst/'sample.npz',indices=ids,q=values)


def decisions(src,dst,motion):
    if not (src/'decisions.npz').is_file():
        return {}
    cp(src,dst,['planner.json'])
    params = read(src/'planner.json')
    d = arrays(src/'decisions.npz')
    np.savez_compressed(dst/'decisions.npz',**d)
    sample_q(src,dst,d)
    k = d['weight'].shape[1]
    times = read(src/'timing.json')
    commands,proposals = [],[]
    denom = np.array(params['denominators'])
    for i,t in enumerate(d['tick']):
        x = int(t)-1440
        row = dict(round=i,tick=t,stage=d['stage'][i],reference_index=d['index'][i],
                   valid=int((d['error'][i,:k]==0).sum()),fallback_reason=d['reason'][i],
                   stopped=d['failed'][i],first_rejected_at=d['first_fail'][i],
                   current_coverage=None,bound=' '.join(map(str,d['grasp'][i])),
                   postcheck=params['errors'][d['first_checked'][i]],first_substep_hits=d['first_hits'][i])
        for name,v in [('start',d['start'][i,:3,3]),('prior',d['prior'][i]),
                       ('weighted_noise',d['weighted'][i,0]),('issued',d['proposed'][i])]:
            vector(row,name,v)
        if not d['failed'][i]:
            actual = motion['tip'][x+5,:3,3]-motion['tip'][x,:3,3]
            vector(row,'achieved',actual)
            row['change_mm'] = float(1.e3*np.linalg.norm(actual-d['prior'][i]))
            np.testing.assert_allclose(actual,d['proposed'][i],rtol=0,atol=1.e-10)
        assert times[i]['tick']==t
        row.update({key:times[i][key] for key in TIME})
        commands.append(row)
        for j in range(k+2):
            valid = d['error'][i,j]==0
            end = d['ok'][i,j,-1]
            label = 'noisy' if j<k else ('reference' if j==k else 'recheck')
            rec = dict(round=i,tick=t,stage=d['stage'][i],lane=j,kind=label,
                       status=params['errors'][d['error'][i,j]],failed_at=d['failed_at'][i,j],
                       completed=d['completed'][i,j],pair=d['pair'][i,j],solver_error=d['solver_error'][i,j],
                       J=d['cost'][i,j] if valid else None,weight=d['weight'][i,j] if j<k else None)
            for field,value in zip(params['terms'],d['terms'][i,j].sum(0)):
                rec['J_'+field] = value if np.isfinite(value) else None
            for key in ('noise','applied','delta'):
                vector(rec,key,d[key][i,j,0])
            if end:
                rec['predicted_C'] = d['covered'][i,j,-1]/9400.
                rec['max_exposure'] = float((d['lost'][i,j,-1]/np.where(denom,denom,np.inf)).max())
                rec['end_peak_ratio'] = d['peak'][i,j,-1]
                rec['end_phase'] = params['phases'][d['phase'][i,j,-1]]
                rec['unbound'] = bool(d['unbind'][i,j].any())
            proposals.append(rec)
    actual = np.load(src/'coverage.npz')['count']
    for row in commands:
        row['current_coverage'] = actual[row['tick']-1440]/9400.
    csvfile(dst/'commands.csv',commands)
    csvfile(dst/'candidates.csv',proposals)
    return d


def time_table(records):
    rows = []
    for label,test in [('all',lambda r:True),('lift',lambda r:r['phase'] in STEPS[:3]),
                       ('return',lambda r:r['phase'] in STEPS[3:])]+[(s,lambda r,s=s:r['phase']==s) for s in STEPS]:
        for mode in MODES:
            trials = [r for r in records[mode] if test(r)]
            rows.append(dict(group=mode,stage=label,**timing(trials),
                     total_s=sum(r['total_ms'] for r in trials)*.001))
    return rows


def forecasts(root,dest,case,mode,d):
    source = root/'diagnostics'/case/mode
    if not (source/'forecast.json').exists():
        return []
    cp(source,dest/'diagnostics'/case/mode,('forecast.json','forecast.npz'))
    rows = []
    for item in read(source/'forecast.json'):
        r = dict(case=case,group=mode,**item)
        for k in ('predicted','actual','release_count','after25','end_count'):
            r[k+'_C'] = r[k]/9400. if r[k] is not None else None
        if d and item['offset']<0:
            i = np.flatnonzero(d['tick']==item['start'])
            if len(i):
                i = int(i[0])
                for name,j in [('reference',-2),('mixed',-1)]:
                    if d['error'][i,j]==0:
                        r['online_'+name] = int(d['covered'][i,j,-1])
                        r['online_'+name+'_C'] = r['online_'+name]/9400.
                        released = np.flatnonzero(d['unbind'][i,j])
                        r['online_'+name+'_released'] = bool(len(released))
                        r['online_'+name+'_first_C'] = int(d['covered'][i,j,0])/9400.
                        r['online_'+name+'_first_x_m'] = float(d['tips'][i,j,0,0,3])
                        if len(released):
                            # The first unbound interval starts one tick after R.
                            r['online_'+name+'_R'] = int(item['start']+5*released[0])
                            r['online_'+name+'_R_delta'] = int(r['online_'+name+'_R']-item['release'])
                r['fallback'] = str(d['reason'][i])
        rows.append(r)
    return rows


def contrast(case,d):
    """Within-decision spread, excluding invalid, reference and mixed paths."""
    if not d:
        return []
    terms = ('target','exposure','action','drift','stretch')
    rows = []
    for i,w in enumerate(d['weight']):
        good = np.flatnonzero(d['error'][i,:len(w)]==0)
        row = dict(case=case,tick=int(d['tick'][i]),stage=str(d['stage'][i]),valid=len(good),
                   weighted_first=not d['reason'][i] and not d['failed'][i])
        if len(good):
            by_term = d['terms'][i,good].sum(axis=1)
            spread = np.ptp(by_term,axis=0)
            row.update({'range_'+k:float(value) for k,value in zip(terms,spread)})
            points = np.ptp(d['covered'][i,good],axis=0)
            row.update(range_J=float(np.ptp(d['cost'][i,good])),
                       effective_n=float(1./(w@w)),max_weight=float(w.max()),
                       peak_point_spread=int(points.max()),end_point_spread=int(points[-1]))
        rows.append(row)
    return rows


def branches(root,dest,case):
    rows = []
    for state in ('S1','S2'):
        src = root/'diagnostics'/case/state
        if not (src/'choice.json').is_file():
            continue
        dto = dest/'diagnostics'/case/state
        selection = read(src/'choice.json')
        rows.append(one_branch(root,case,state,src,dto,True))
        for option in selection['options']:
            if option['row']==selection['chosen']['row']:
                continue
            name = 't'+str(option['tick'])
            rows.append(one_branch(root,case,state,src/name,dto/name,False))
    return sorted(rows,key=lambda r:(r['state'],r['tick']))


def fork_exposure(root,folder,positions):
    """Actual worst exposure at the same tick as the 25-step forecast."""
    if not len(positions):
        return None
    from types import SimpleNamespace
    from score import Rays
    rays = Rays(root/'lib/vertical.so')
    pitch = read(folder/'config.json')['target']['pitch_m']
    worst = 0.
    with np.load(folder/'masks.npz') as s:
        for k in PROTECTED:
            pos = s[k+'_xyz']
            original = s[k+'_covered'][0]
            if original.any():
                region = SimpleNamespace(xy=pos[:,:2],z=pos[:,2],pitch=pitch)
                _,dist = rays.project(positions,s['faces'],region,True)
                worst = max(worst,float((~np.isfinite(dist[0])&original).sum()/original.sum()))
    return worst


def one_branch(root,case,state,src,dto,focus):
    cp(src,dto,('choice.json','fork_pair.json','single_move.npz'))
    pred = arrays(src/'single_move.npz')
    denom = np.array(read(root/case/'B/planner.json')['denominators'])
    report = read(src/'fork_pair.json')
    a,b = report['rule_first'],report['mppi_first']
    assert a['prefix_state']==b['prefix_state'] and a['selection']==b['selection']
    choice = a['selection']
    row = dict(case=case,state=state,focus=focus,active_count=a['prefix_state']['active_count'],
               active_equal=a['prefix_state']['contact']==b['prefix_state']['contact'],
               raw_slots_equal=a['buffer_hashes']['aggregate']==b['buffer_hashes']['aggregate'],
               differing_buffers=' '.join(k for k,v in a['buffer_hashes'].items()
                                       if k!='aggregate' and v!=b['buffer_hashes'][k]),**choice)
    row['predicted_rule_C'] = choice['reference_points']/9400.
    row['predicted_mppi_C'] = choice['mixed_points']/9400.
    for i,label in enumerate(('rule','mppi')):
        row['single_'+label+'_code'] = int(pred['error'][i])
        if pred['ok'][i,-1]:
            row['single_'+label+'_C'] = int(pred['covered'][i,-1])/9400.
            row['single_'+label+'_max_loss'] = float((pred['lost'][i,-1]/np.where(denom,denom,np.inf)).max())
    for name,r in report.items():
        files = ['active.npz','states.json','scores.json','result.json','audit.json','events.json','fork.json']
        files += ['coverage.npz','windows.npz','intersections.npz'] if focus else ['prefix.json']
        cp(src/name,dto/name,files)
        row[name+'_reason'] = ' | '.join(r['reasons'])
        events = read(src/name/'events.json')
        releases = [e['tick'] for e in events if e['event']=='release']
        key_index = int(state[-1])-1
        release = releases[key_index] if len(releases)>key_index else None
        # Only this timestamp has the same 25-step horizon as single_move.npz.
        row['forecast_tick'] = choice['tick']+25
        with np.load(src/name/'coverage.npz') as measure:
            hit = np.flatnonzero(measure['tick']==row['forecast_tick'])
            n = int(measure['count'][hit[0]]) if len(hit) else None
        row[name+'_at_forecast_points'] = n
        row[name+'_at_forecast_C'] = n/9400. if n is not None else None
        row[name+'_R'] = release
        row[name+'_R_shift'] = release-choice['release'] if release is not None else None
        for k in ('release_points','after25_points'):
            row[name+'_'+k] = r[k]
            row[name+'_'+k+'_C'] = r[k]/9400. if r[k] is not None else None
        if r['state']:
            row[name+'_tick'] = r['state']['tick']
            row[name+'_stable'] = r['state']['stable']
            row[name+'_settled'] = r['score']['right_calf']['fraction']
            row[name+'_max_loss'] = max(r['score'][k]['exposed'] or 0 for k in PROTECTED)
        # Enough evidence to recompute the fork state and settled projection.
        file = src/name/('raw.npz' if focus else 'suffix.npz')
        with np.load(file) as z:
            idx = choice['tick']-1440 if focus else 0
            marks = np.array([1440,choice['tick'],int(z['tick'][-1])])
            assert z['tick'][idx]==choice['tick']
            subset = {}
            for field in ('q','v'):
                if focus:
                    subset[field] = z[field][[0,idx,-1]]
                else:
                    with np.load(dto.parent/name/'trace.npz') as ref:
                        subset[field] = np.stack([ref[field][0],*z[field][[0,-1]]])
            # Store both release projections, even when the early-stop times differ.
            ticks = [release+dt for dt in (0,25) if release is not None and release+dt<=marks[-1]]
            subset['release_ticks'] = np.array(ticks,dtype=np.int64)
            positions = z['q']
            subset['release_q'] = positions[subset['release_ticks']-z['tick'][0]]
            first = row['forecast_tick']-z['tick'][0]
            subset['forecast_q'] = positions[first:first+1]
            row[name+'_at_forecast_max_loss'] = fork_exposure(root,src/name,subset['forecast_q'])
            np.savez_compressed(dto/name/'trace.npz',tick=z['tick'][idx:],marks=marks,
                **subset,j=z['j'][idx:],tip=z['tip'][idx:],gap=z['gap'][idx:],
                phase=z['phase'][idx:],ids=z['ids'][idx:])
    if a['state'] and b['state'] and a['state']['stable'] and b['state']['stable']:
        for name in ('settled','max_loss'):
            row['mppi_minus_rule_'+name] = row['mppi_first_'+name]-row['rule_first_'+name]
        signed = row['mppi_minus_rule_settled']*(1 if state=='S1' else -1)
        row['reversal_C'] = choice['delta_target']<0 and signed>0
        row['reversal_loss'] = choice['delta_loss']<0 and row['mppi_minus_rule_max_loss']>0
        if not pred['error'].any():
            row['single_delta_C'] = row['single_mppi_C']-row['single_rule_C']
            row['single_delta_loss'] = row['single_mppi_max_loss']-row['single_rule_max_loss']
            row['single_reversal_C'] = row['single_delta_C']*(1 if state=='S1' else -1)<0 and signed>0
            row['single_reversal_loss'] = row['single_delta_loss']<0 and row['mppi_minus_rule_max_loss']>0
    return row


def development(dev,dst):
    # Dev never participates in a denominator or the estimate of timing on formal runs.
    if dev is None:
        return
    if dev.is_dir() and (dev/'pilot1/result.json').exists():
        out = dst/'development'
        cp(dev,out,['smoke.log','smoke2.log','zero.log','zero2.log','four.json','solo.json',
                    'unit1/tests.json','pilot1.log','pilot2.log'])
        values = []
        hashes = {}
        for label in ('pilot1','pilot2'):
            src = dev/label
            report,trace = outcome(src,label,0,'B')
            values.append(report)
            cp(src,out/label,['condition.json','result.json','scores.json','states.json','audit.json',
                              'events.json','intersections.npz','timing.json','planner.json'])
            for f in ('raw.npz','decisions.npz','predicted_q.npy','events.json','masks.npz','timing.json'):
                hashes[label+'/'+f] = sha(src/f)
            # Compact readable evidence of exclusions, including the first pilot collision.
            z = arrays(src/'decisions.npz')
            np.savez_compressed(out/label/'rounds.npz',**{k:z[k] for k in ('tick','stage','weight','reason',
                'proposed','prior','failed','error','failed_at','cost','terms','pair','first_hits')})
        csvfile(out/'pilots.csv',values)
        keep(out/'origin.json',dict(root=str(dev),sha256=hashes))
        # Preserve diagnostic failures and the legacy-vs-restored reset test.
        for label,files in [('first_diagnostic',['warm6.log','diag6.log','diagnostics/standard/S1/choice.json']),
                            ('second_diagnostic',['diag6.log','S1/rule_first/fork.json','S1/mppi_first/fork.json']),
                            ('third_diagnostic',['diag6.log','S1/choice.json'])]:
            if (dev/label).is_dir():
                cp(dev/label,out/label,files)
        if (dev/'legacy_reset.json').is_file():
            cp(dev,out,['legacy_reset.json','probe.log','minimal.json','changes.json'])


def manifest(root):
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*'))
            if p.is_file() and p!=root/'sha256.json'}


def write_review(root,dest,dev):
    verify(root)
    records = read(root/'runs.json')
    assert len(records)==10 and all(x['returncode']==0 for x in records)
    dest.mkdir(exist_ok=False,parents=True)
    cp(root,dest,['lock.json','runs.json','environment.txt','fallback_tests.json','pretest/verification.json',
                  'pretest/main/scores.json','pretest/main/states.json','pretest/main/result.json',
                  'pretest/zero/tests.json','pretest/restoration.json','pretest/solo.json','pretest/four.json'])
    files = [root/'lock.json',root/'runs.json',root/'environment.txt',root/'fallback_tests.json']
    for section in ('pretest','diagnostics',*NAMES.values()):
        files.extend(f for f in sorted((root/section).rglob('*')) if f.is_file())
    hashes = {p.relative_to(root).as_posix():sha(p) for p in files}
    keep(dest/'raw_sha256.json',hashes)
    from capture6 import trace as capture_trace
    rows,release,forks,regions,capture = [],[],[],[],[]
    spans = []
    shared = {}
    timings = {mode:[] for mode in MODES}
    for shift,case in NAMES.items():
        cp(root/case,dest/case,['pair.json','A.log','B.log'])
        for mode in MODES:
            src,dst = root/case/mode,dest/case/mode
            stats,trace = outcome(src,case,shift,mode)
            witness = root/'diagnostics'/case/mode/'witness.npz'
            stats['strict_crossings'] = 0
            if stats['hit_steps']:
                cp(witness.parent,dst,['witness.npz'])
                stats['strict_crossings'] = int((np.load(witness)['face0']>=0).sum())
            rows.append(stats)
            motion = data_files(src,dst,shared,trace)
            executed(src,dst,motion)
            capture.extend(capture_trace(src,dst,case,mode))
            d = decisions(src,dst,motion)
            if d:
                spans.extend(contrast(case,d))
                replay = root/'diagnostics'/case/mode
                cp(replay,dst,['reorder.json','reorder.npz'])
                rerun = read(replay/'reorder.json')
                stats.update(replay_identical=rerun['identical'],replay_max_mm=rerun['max_mm'],
                             replay_weight_max_delta=rerun['weight_max_change'])
            timings[mode].extend(read(src/'timing.json'))
            release.extend(forecasts(root,dest,case,mode,d))
            states = read(src/'states.json')
            for stage,result in read(src/'scores.json').items():
                for region,values in result.items():
                    regions.append(dict(case=case,y_mm=shift,group=mode,stage=stage,region=region,
                              tick=states[stage]['tick'],stable=states[stage]['stable'],**values))
            print(case,mode,stats['status'],stats.get('decisions'),stats.get('S1'),stats.get('S2'),
                  stats.get('max_loss'),flush=True)
        forks.extend(branches(root,dest,case))
    np.savez_compressed(dest/'regions.npz',**shared)
    pairs = paired(rows,root)
    times = time_table(timings)
    report = dict(results=rows,pairs=pairs,timing=times,release=release,branches=forks,regions=regions,capture=capture,
                  contrast=spans)
    for key,values in report.items():
        csvfile(dest/(key+'.csv'),values)
    keep(dest/'report.json',report)
    development(dev,dest)
    for case in NAMES.values():
        meta = read(root/'media'/(case+'.json'))
        ext = '.mp4' if meta['codec_name']=='h264' else '_timeout.png'
        cp(root/'media',dest/'media',[case+suffix for suffix in ('.json',ext,'_stages.png')])
    from horizons6 import chart
    (dest/'horizons.svg').write_bytes(chart(forks).encode('utf8'))
    from viewer6 import publish
    publish(dest)
    keep(dest/'sha256.json',manifest(dest))
    print('Review',dest,'files',len(read(dest/'sha256.json')),'bytes',
          sum(p.stat().st_size for p in dest.rglob('*') if p.is_file()),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('results',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--development',type=Path,default=None)
    a = parser.parse_args()
    write_review(a.results,a.dest,a.development)
