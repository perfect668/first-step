"""Build self-contained numerical evidence and small logs. Raw 120 Hz arrays stay on server."""
import argparse,itertools,shutil,os,csv
from pathlib import Path
import numpy as np
from common7 import *
from measure7 import outcomes,counts,times,mppi,stats
from trace7 import audit_policy
from data7 import combine
from lock7 import now,verify
from freeze7 import check_lock
from features7 import Policy,IDS,forward,XYZ

DEST = root()/'bundle/m7'
REV = DEST/'evidence'
OLD = BASE/'m6/evidence'
M6 = ('standard','minus10','minus20','plus10','plus20')
DETAILS = ('condition.json initial.json result.json record.json events.json config.json states.json '
           'scores.json local.json capture.json timing.json support.json strain.json audit.json '
           'motion.npz coverage.npz masks.npz mesh.npz capture.npz support_checks.npz windows.npz '
           'intersections.npz strain.npz network.npz steps.npz decisions.npz network_check.json '
           'observations.npz planner.json complete.json').split()


def copied(src,dest,files):
    dest.mkdir(parents=True,exist_ok=True)
    for name in files:
        if (src/name).is_file():
            shutil.copyfile(src/name,dest/name)


def pack_cases(o,dest,formal=False):
    keys = read(o/'dataset.json')
    examples = {k:teacher(k) for k in keys['train']+keys['validation']}
    if formal:
        examples.update({k:o/'formal'/k/'A' for k in read(o/'freeze.json')['keys']})
    dest.mkdir(exist_ok=True,parents=True)
    qs,vs = {},{}
    meta = []
    for k,p in examples.items():
        with np.load(p/'settling0.npz') as f:
            qs[k],vs[k] = f['q'][-1],f['v'][-1]
        init = read(p/'initial.json')
        m = load(p/'masks.npz')
        np.testing.assert_array_equal(qs[k],m['q'][0])
        assert digest(qs[k])==init['q'] and digest(vs[k])==init['v']
        meta.append(dict(**spec(k),**init,stable=read(p/'states.json')['S0']['stable']))
    assert len({x['q'] for x in meta})==len(meta)
    assert len({x['static'] for x in meta})==len({x['topology'] for x in meta})==1
    np.savez_compressed(dest/'S0.npz',names=list(qs),q=np.stack(list(qs.values())),v=np.stack(list(vs.values())))
    previous = {}
    m6lock = read(OLD/'sha256.json')
    for n in M6:
        sub = n+'/A/masks.npz'
        assert sha(OLD/sub)==m6lock[sub]
        with np.load(OLD/sub) as z:
            previous['m6_'+n] = z['q'][0]
    pairs = []
    for a,b in itertools.combinations({**qs,**previous},2):
        if a not in qs:
            continue
        dv = qs[a].astype(float)-(qs[b] if b in qs else previous[b])
        dist = np.linalg.norm(dv,axis=1)*1000.
        pairs.append(dict(left=a,right=b,identical=bool(dist.max()==0.),
                   rms_mm=float(np.sqrt(np.mean(dist**2))),median_mm=float(np.median(dist)),
                   max_mm=float(dist.max()),max_vertex=int(dist.argmax())))
    same = [(r['left'],r['right']) for r in pairs if r['identical']]
    assert same==[(f'tr{i:02d}','m6_'+k) for i,k in enumerate(M6[:3])]
    table(dest/'initial.csv',meta)
    table(dest/'distances.csv',pairs)
    print('UNIQUE',len(meta),'S0',same,flush=True)
    return meta


def held_steps(p,rootref,case,mode):
    d = load(p/'motion.npz')
    coverage = load(p/'coverage.npz')['count']
    commands = []
    for j in range(0,len(d['tick'])-1,5):
        e = j+5
        if d['phase'][e] not in STAGES:
            continue
        row = dict(case=case,group=mode,tick=int(d['tick'][j]),end=int(d['tick'][e]),phase=d['phase'][e],
                   held=' '.join(str(x) for x in d['ids'][j] if x>=0),gap_m=d['gap'][j],
                   from_fraction=coverage[j]/9400.,to_fraction=coverage[e]/9400.)
        for axis,idx in zip('xyz',range(3)):
            row['from_'+axis] = float(d['tip'][j,idx,3])
            row['to_'+axis] = float(d['tip'][e,idx,3])
            row['command_'+axis] = float(d['goal'][e,idx,3])
            row['actual_d'+axis] = row['to_'+axis]-row['from_'+axis]
        commands.append(row)
    return commands


def development(o,rev):
    manifest = read(o/'dataset.json')
    folder = rev/'development'
    folder.mkdir(exist_ok=True,parents=True)
    copied(o,rev,['start.json','dataset.json','environment.txt','teacher_probe.json'])
    copied(o/'teacher/tr00',folder/'tr00',['steps.npz','record.json','time.csv','events.json'])
    pilots = []
    for name,training,step in [('early','pilot',2000),('direct','pilot',4000),('second','pilot2',6500)]:
        p = o/'pilot'/name
        model = o/'training'/training/f'step{step}.npz'
        assert read(p/'initial.json')==read(teacher('tr00')/'initial.json')
        assert sha(model)==read(p/'condition.json')['model_sha256']
        record = audit_policy(p,model)
        pilots.append(dict(run=name,training=training,step=step,hash=sha(model),**record,
                           **outcomes(p,teacher('tr00'))))
    table(folder/'pilot.csv',pilots)
    demo = [outcomes(teacher(k)) for k in manifest['train']+manifest['validation']]
    table(folder/'teacher.csv',demo)
    info = {split:counts([r for r in demo if r['case'] in manifest[split]]) for split in ('train','validation')}
    info['first24'] = counts(demo[:24])
    dump(folder/'teacher.json',info)
    data = {}
    for split in ('train','validation'):
        _,data[split] = combine([teacher(k) for k in manifest[split]],split)
        np.savez_compressed(folder/(split+'.npz'),**data[split])
    for d in sorted((o/'imitation').glob('*')):
        if not (d/'summary.json').exists():
            continue
        out = folder/d.name
        copied(d,out,['results.csv','summary.json'])
        paths = [d/k for k in manifest['train']]
        man,t = combine(paths,'train')
        np.savez_compressed(out/'train.npz',**t)
        all_labels = []
        for p in paths:
            if not (p/'labels.npz').exists():
                continue
            z = load(p/'labels.npz')
            a = load(p/'network.npz')
            np.testing.assert_array_equal(z['before'],z['after'])
            np.testing.assert_array_equal(z['student'],a['action'])
            select = {k:v for k,v in z.items() if k not in ('before','after','obs')}
            select.update(issued=a['issued'],case=np.repeat(p.name,len(z['tick'])))
            all_labels.append(select)
        np.savez_compressed(out/'labels.npz',**{k:np.concatenate([v[k] for v in all_labels]) for k in all_labels[0]})
        assert sum(r['n'] for r in man)==read(d/'summary.json')['labels']['issued_valid']
    validation,models,summary = [],{},{}
    modeldir = DEST/'models'
    modeldir.mkdir(parents=True,exist_ok=True)
    for p in sorted((o/'training').glob('*')):
        if not (p/'training.json').exists():
            continue
        name = p.name
        dst = folder/name
        copied(p,dst,['training.json','metrics.csv','curve.csv','choice.json','order.npz'])
        if not (p/'choice.json').exists():
            continue
        sel = read(p/'choice.json')
        best = sel['best']
        model = o/best['weight']
        assert sha(model)==best['sha256']
        shutil.copyfile(model,modeldir/(name+'.npz'))
        models[name] = best
        for ctl in sel['evaluated']:
            runs = o/'validation'/ctl['key']
            rows = []
            for k in manifest['validation']:
                path = runs/k
                why = audit_policy(path,o/ctl['weight']) if (path/'network.npz').exists() else {}
                row = dict(training=name,step=ctl['step'],selected=ctl['step']==best['step'],
                           **outcomes(path,teacher(k)),**why)
                validation.append(row)
                rows.append(row)
            assert counts(rows)==ctl['validation']
            summary[ctl['key']] = ctl
    table(folder/'validation.csv',validation)
    dump(folder/'assessments.json',summary)
    dump(modeldir/'models.json',models)
    print('DEVELOPMENT',list(models),len(validation),'validation attempts',flush=True)


def copy_trace(folder,dest,full=True):
    if not full:
        copied(folder,dest,('result.json states.json audit.json initial.json condition.json '
                             'record.json network_check.json capture.json local.json complete.json').split())
        return
    copied(folder,dest,DETAILS)
    events = read(folder/'events.json')
    ticks = sorted(set(e['tick'] for e in events if e['event'] in ('close','release','state','rescan')))
    tick = np.asarray(ticks)
    raw = np.load(folder/'raw.npz')
    q = raw['q']
    np.savez_compressed(dest/'contacts.npz',tick=tick,q=q[tick-1440],v0=raw['v'][0])
    trace = load(folder/'local.npz')
    for stage in ('S1','S2'):
        if stage+'_edges' in trace:
            ids = np.unique(trace[stage+'_edges'])
            trace[stage+'_ids'] = ids
            trace[stage+'_xyz'] = q[trace[stage+'_tick']-1440][:,ids]
    np.savez_compressed(dest/'local.npz',**trace)
    if not read(folder/'states.json')['S0']['stable']:
        q0 = load(folder/'settling0.npz')
        np.savez_compressed(dest/'timeout.npz',**q0)
    raw.close()


def analysis_decisions(dest,case,d,info,motion):
    iterations,paths,long = [],[],[]
    cost = d['cost']
    lab = info['errors']
    ids = load(dest/'observations.npz')['rows']
    for j,tick in enumerate(d['tick']):
        fallback = d['reason'][j]
        change = d['issued'][j]-d['ref_action'][j,0]
        a,b = cost[j,8:]
        paired = np.isfinite(a) and np.isfinite(b)
        mag = None
        offset = None
        if not d['fatal'][j]:
            mag = float(np.linalg.norm(change)*1e3)
            i = tick-1440
            offset = float(np.linalg.norm(motion['tip'][i+5,:3,3]-motion['tip'][i,:3,3]-d['ref_action'][j,0])*1e3)
        row = dict(case=case,tick=tick,phase=d['phase_name'][j],network_calls=d['ref_active'][j].sum(),
                   candidates=int((d['error'][j,:8]!=7).sum()),valid=int(np.isfinite(cost[j,:8]).sum()),
                   reference_cost=a if np.isfinite(a) else None,mixed_cost=b if np.isfinite(b) else None,
                   higher=(b>a if paired else None),cost_delta=(b-a if paired else None),
                   fallback=fallback,stopped=d['fatal'][j],delta_mm=mag,actual_delta_mm=offset,
                   changed=bool(mag is not None and mag>1.e-4))
        for name,u in zip(('network','issued'),(d['ref_action'][j,0],d['issued'][j])):
            row.update({name+'_'+k+'_mm':v*1000 if np.isfinite(v) else None for k,v in zip('xyz',u)})
        iterations.append(row)
        for lane in range(10):
            ok = d['error'][j,lane]==0
            trajectory = dict(case=case,tick=tick,lane=lane,kind='sample' if lane<8 else ('reference' if lane==8 else 'mixed'),
                        status=lab[d['error'][j,lane]],failed_at=d['failed_at'][j,lane],
                        unbound=bool(d['unbind'][j,lane].any()),completed_physics=d['completed'][j,lane],
                        cost=cost[j,lane] if ok else None,weight=d['weights'][j,lane] if lane<8 else None)
            if ok:
                trajectory.update(dict(zip(info['terms'],d['terms'][j,lane].sum(0))))
            paths.append(trajectory)
        if j in ids:
            x = d['ref_x'][j]
            for h in range(5):
                q = x[h,:XYZ].reshape(-1,3)
                diff = np.linalg.norm(q-x[0,:XYZ].reshape(-1,3),axis=1)
                step = dict(case=case,tick=tick,h=h+1,sim_input_tick=tick+h*5,sim_end_tick=tick+(h+1)*5,
                     max_point_from_first_mm=float(diff.max())*1000,
                     input_sha256=digest(x[h]),phase=info['phases'][d['phase'][j,8,h]])
                step.update({'tip_'+k:x[h,XYZ+i] for i,k in enumerate('xyz')})
                step.update({'network_'+k+'_mm':d['ref_action'][j,h,i]*1000 for i,k in enumerate('xyz')})
                for i in range(10):
                    step.update({f'lane{i}_covered':d['covered'][j,i,h],f'lane{i}_cost':d['terms'][j,i,h].sum()})
                long.append(step)
    table(dest/'iterations.csv',iterations)
    table(dest/'candidates.csv',paths)
    if long:
        table(dest/'reference_examples.csv',long)
    return iterations


def summarize(o,rev,config):
    raw = o/'formal'
    target = rev/'formal'
    target.mkdir(exist_ok=True,parents=True)
    copied(raw,target,['runs.json'])
    copied(o,rev,['freeze.json','selection.json','retention.json'])
    copied(OLD,rev,['regions.npz'])
    assert sha(rev/'regions.npz')==read(OLD/'sha256.json')['regions.npz']
    results,pairs,capture,steps,latency,decisions = [],[],[],[],[],[]
    stats_by_key = {}
    for key in config['keys']:
        src = raw/key
        display = target/key
        copied(src,display,['pair.json'])
        pair = read(src/'pair.json')
        trio = []
        for mode in 'ABC':
            p,sub = src/mode,display/mode
            r = outcomes(p)
            r.update(comparable=pair['comparable'])
            assert read(p/'initial.json')==pair['initial']
            copy_trace(p,sub)
            capture.extend(read(sub/'capture.json'))
            steps += held_steps(p,None,key,mode)
            latency.extend([dict(case=key,group=mode,**t) for t in read(p/'timing.json')])
            if mode=='C' and (p/'decisions.npz').is_file():
                d = load(p/'decisions.npz')
                plan = read(p/'planner.json')
                analysis_decisions(sub,key,d,plan,load(p/'motion.npz'))
                stats_by_key[key] = mppi(d)
                r.update({k:stats_by_key[key][k] for k in ('changed','issued','fallbacks','comparable','worse','unavailable')
                          if k!='comparable'})
                r['cost_pairs'] = stats_by_key[key]['comparable']
                decisions.append(d)
            results.append(r)
            trio.append(r)
        item = dict(case=key,comparable=pair['comparable'])
        for u,r in zip('ABC',trio):
            for field in ['initialized','S1','uncovered','found','grabbed2','margin_mm','S2','recovered','effective','passed','first_failure']:
                item[u+'_'+field] = r.get(field)
        for i,j in ((1,0),(2,0),(2,1)):
            for col in ('S1','S2','S1_max_loss','S2_max_loss','S1_local_peak','S2_local_peak','margin_mm','passed'):
                x,y = trio[i].get(col),trio[j].get(col)
                item['ABC'[i]+'_minus_'+'ABC'[j]+'_'+col] = x-y if pair['comparable'] and x is not None and y is not None else None
        pairs.append(item)
    table(rev/'results.csv',results)
    table(rev/'pairs.csv',pairs)
    table(rev/'timing.csv',latency)
    table(rev/'capture.csv',capture)
    table(rev/'executed.csv',steps)
    total = {mode:[r for r in results if r['group']==mode] for mode in 'ABC'}
    report = dict(attempted=len(pairs),paired=sum(x['comparable'] for x in pairs),
                  all={k:counts(y) for k,y in total.items()},
                  matched={k:counts([x for x in y if x['comparable']]) for k,y in total.items()},
                  time={k:times([r for r in latency if r['group']==k]) for k in 'ABC'},cases=stats_by_key)
    if decisions:
        joint = {k:np.concatenate([d[k] for d in decisions]) for k in ('fatal','issued','ref_action','cost','reason','error','unbind','ref_active')}
        report['planning'] = mppi(joint)
    dump(rev/'report.json',report)
    print('FORMAL',report['paired'],[report['all'][k]['passed'] for k in 'ABC'],flush=True)
    pre = (o/config['test']).parent
    copied(pre,rev/'pretest',['verification.json'])
    for group in 'BZC':
        copy_trace(pre/group,rev/'pretest'/group,False)
    copied(pre/'B',rev/'pretest/B',['network.npz'])
    copied(pre/'Z',rev/'pretest/Z',['network.npz'])
    zero = load(pre/'Z/decisions.npz')
    np.savez_compressed(rev/'pretest/zero.npz',**{k:zero[k] for k in ('tick','ref_action','ref_active','noise','issued','fatal','reason','cost','weights')})
    compact = rev/'pretest/C'
    copied(pre/'C',compact,['network.npz','decisions.npz','observations.npz','planner.json','motion.npz','masks.npz','mesh.npz'])
    analysis_decisions(compact,pre.name,load(pre/'C/decisions.npz'),read(pre/'C/planner.json'),load(pre/'C/motion.npz'))


def raw_index(o,rev):
    roots = [p for p in sorted(o.rglob('*')) if p.is_file() and
                  p.relative_to(o).parts[0] not in ('bundle','media','export','tmp') and
                  not p.name.endswith('.tmp')]
    hashes = {p.relative_to(o).as_posix():sha(p) for p in roots}
    dump(rev/'raw_sha256.json',hashes)
    dump(rev/'storage.json',dict(root=str(o),files=len(roots),bytes=sum(p.stat().st_size for p in roots)))
    print('SERVER_FILES',len(hashes),flush=True)


if __name__=='__main__':
    a = argparse.ArgumentParser()
    a.add_argument('op',choices=['initial','training','formal','raw','all'])
    opt = a.parse_args()
    o = root()
    verify(o)
    REV.mkdir(exist_ok=True,parents=True)
    if opt.op=='initial':
        pack_cases(o,REV)
    if opt.op in ('all','training'):
        development(o,REV)
        shutil.copytree(o/'alignment',REV/'alignment',dirs_exist_ok=True)
    if opt.op in ('all','formal'):
        freeze = check_lock(o)
        pack_cases(o,REV,True)
        summarize(o,REV,freeze)
        from forecast7 import audit as audit_forecast
        audit_forecast(REV,o,True)
    if opt.op in ('all','raw'):
        raw_index(o,REV)
