"""Independent replay checks for a portable M6 review. Requires Python and NumPy only."""
import argparse
import csv
import hashlib
import importlib.util
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
spec = importlib.util.spec_from_file_location('check_m5',REPO/'m5/verify.py')
m5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m5)
read,load,sha = m5.read,m5.load,m5.sha
equal,near = np.testing.assert_array_equal,np.testing.assert_allclose
NAMES = {0:'standard',-20:'minus20',20:'plus20',-10:'minus10',10:'plus10'}
ORDER = ('to_knee','turn','place','spread','to_foot','drape')
PARTS = m5.PROTECT
TERMS = ['target','exposure','action','drift','stretch']
TIME = ('total_ms','path_ms','sync_ms','sim_ms','score_ms','kin_ms','feedback_ms','other_ms')
PARENT = '6b027b0bcf00e0f098be92989ccf3934863cd8ec'


def contact_digest(x):
    a = np.ascontiguousarray(x)
    h = hashlib.sha256(str((a.dtype,a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def table(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def hashes(root,raw):
    assert __debug__, 'Run without python -O'
    lock = read(root/'lock.json')
    base = read(HERE/'base.json')
    assert lock['files']==len(base)==55 and lock['assets']==135
    assert lock['parent']==lock['params']['parent']==PARENT
    assert lock['params']==read(HERE/'m6.json')
    assert lock['params']['scenario_seed']==read(REPO/'m4/config.json')['seed']
    assert lock['params']['shifts_mm']==list(NAMES)
    assert lock['enjade']=='8d4b3c334b4d2cdac0c2012a9de39143db673485'
    for folder,items in ((root,read(root/'sha256.json')),(REPO,base),(HERE,lock['hashes'])):
        for name,digest in items.items():
            assert sha(folder/name)==digest,name
    hashes = read(root/'raw_sha256.json')
    if raw:
        for name,digest in hashes.items():
            assert sha(raw/name)==digest,name
    t = root/'pretest'
    vt = read(t/'verification.json')
    assert vt['replay']==vt['expected']==read(REPO/'m5/evidence/raw_sha256.json')['main/raw.npz']
    assert vt['prior_scores'] and read(t/'main/scores.json')==read(REPO/'m5/evidence/main/scores.json')
    for key,ok in vt['zero_equal'].items():
        assert ok and hashes['pretest/main/'+key]==hashes['pretest/zero/'+key]==hashes['standard/A/'+key]
    assert hashes['standard/A/raw.npz']==vt['expected']
    past = read(REPO/'m5/evidence/raw_sha256.json')
    for case,prior in [('standard','main'),('minus20','minus20'),('plus20','plus20')]:
        assert hashes[case+'/A/raw.npz']==past[prior+'/raw.npz']
    faults = read(root/'fallback_tests.json')
    assert faults['kind']=='posthoc_software_fault_injection' and faults['extreme_cost_normalization']
    assert [(x['reason'],x['rechecks'],x['stopped']) for x in faults['checks']]==[
       ('no_valid',1,False),('no_contrast',1,False),('no_contrast',1,False),
       ('mix_collision',2,False),('mix_speed',2,False),('mix_collision',2,True)]
    rset = read(t/'restoration.json')
    fixture = load(HERE/'reset_cases.npz')
    assert rset['fixture_sha256']==sha(HERE/'reset_cases.npz')
    assert len(rset['tests'])==vt['regressions']==len(fixture['row'])
    assert rset['order']==[7,2,5,0,3,6,1,4]
    for i,r in enumerate(reversed(rset['tests'])):
        for col in ('case','row','tick','original_max_mm','original_delta_mm'):
            assert r[col]==fixture[col][i]
        assert r['before']==r['after'] and r['max_mm']==0
    assert rset['restore_plan'] and rset['initial_plans']['1']==rset['initial_plans']['4']
    prior = root/'development/legacy_reset.json'
    if prior.is_file():
        previous = read(prior)
        assert not previous['restore_plan']
        for name in ('initial_plans','order','fixture_sha256'):
            assert previous[name]==rset[name]
        for a,b in zip(previous['tests'],rset['tests'],strict=True):
            for field in ('case','row','tick','original_max_mm','original_delta_mm'):
                assert a[field]==b[field]
            assert (a['before']!=a['after'])==(a['max_mm']>0)
    tests = read(t/'zero/tests.json')
    assert len(tests)==vt['checks']>=6 and {r['phase'] for r in tests}==set(ORDER)
    for r in tests:
        assert r['before']==r['after'] and r['zero_noise_reason']=='no_contrast'
        assert set(r['matched'])>={'q','cost','terms','weight','mixed','j','tips','lost'}
        equal(sorted(r['order']),np.arange(lock['params']['K']))
        assert r['order']!=sorted(r['order'])
        if raw:
            a,b = [load(raw/'pretest/zero'/(str(r['tick'])+'_'+k+'.npz')) for k in ('base','permuted')]
            for key in a:
                equal(a[key],b[key])
    warm = []
    for label,size in [('solo',1),('four',4)]:
        s = read(t/(label+'.json'))
        assert s['size']==size and s['cloth']==1891 and s['total']==6712
        assert size==1 or s['independent']
        for trial in s['trials']:
            assert trial['status']['completed']==25 and trial['status']['error']==0
        warm += [trial['sha256'] for trial in s['trials']]
        near(np.median([x['roll_ms'] for x in s['trials'][1:]]),vt[label+'_ms'])
    assert len(set(warm))==1 and vt['warm_endpoint_identical']
    runs = read(root/'runs.json')
    assert [(r['case'],r['mode']) for r in runs]==[(n,k) for n in NAMES.values() for k in 'AB']
    assert all(r['returncode']==0 and r['seed']==lock['params']['noise_seed'] and
               r['result']==read(root/r['case']/r['mode']/'result.json') for r in runs)
    assert lock['utc']<=runs[0]['start_utc']
    assert all(x['end_utc']<=y['start_utc'] for x,y in zip(runs,runs[1:]))
    return lock['params']


def local(folder,row,mesh,events,raw,motion):
    trace = load(folder/'local.npz')
    equal(trace['tick'],motion['tick'])
    assert trace['face'].max()==row['face_max']
    near(trace['min_x'].min(),row['face_min_x_m'])
    assert not trace['face'][trace['min_x']>read(folder/'config.json')['face_end_x']].any()
    if raw:
        equal(trace['min_x'],raw['q'][:,:,0].min(1))
    starts = [r for r in events if r['event']=='close']
    stops = [r for r in events if r['event']=='release']
    for i,r in enumerate(starts):
        if not r['ids']:
            continue
        name = 'S'+str(i+1)+'_'
        t = r['tick']
        last = stops[i]['tick'] if i<len(stops) else row['last']
        equal(trace[name+'tick'],np.arange(t,last+1))
        faces = mesh['faces']
        edges = set()
        for face in faces[np.isin(faces,r['ids']).any(axis=1)]:
            for a,b in zip(face,np.roll(face,-1)):
                edges.add(tuple(sorted((int(a),int(b)))))
        equal(trace[name+'edges'],sorted(edges))
        ids = np.unique(trace[name+'edges'])
        equal(ids,trace[name+'ids'])
        u,v = np.searchsorted(ids,trace[name+'edges']).T
        xyz = trace[name+'xyz'].astype(float)
        if raw:
            equal(xyz,raw['q'][t-1440:last-1439][:,ids])
        ref = mesh['rest'][ids].astype(float)
        ratio = np.linalg.norm(xyz[:,u]-xyz[:,v],axis=-1)/np.linalg.norm(ref[u]-ref[v],axis=-1)
        near(ratio,trace[name+'ratio'],rtol=1.e-12)
        near([ratio.max(),np.percentile(ratio,99),np.percentile(ratio,99,axis=1).max()],
             [row[name+'local_peak'],row[name+'local_p99'],row[name+'max_spatial_p99']],atol=1.e-12)
        assert row[name+'peak_tick']==t+np.argmax(ratio.max(axis=1))


def timing(items,row):
    assert len(items)==row['decisions']
    if not items:
        return
    for k in TIME:
        x = np.asarray([r[k] for r in items])
        assert (x>=0).all() and np.isfinite(x).all()
        near(np.percentile(x,[50,95]),[row[k+'_median'],row[k+'_p95']],atol=1.e-9)
    assert row['within_period']==sum(r['total_ms']<=1000/24 for r in items)
    for r in items:
        near(r['total_ms'],sum(r[k] for k in TIME[1:]),atol=1.e-8,rtol=1.e-10)


def costs(folder,params,masks,motion,records,row,grids,mesh,raw):
    d = load(folder/'decisions.npz')
    model = read(folder/'planner.json')
    n,k = d['weight'].shape
    h = params['H']
    assert model['params']==params and model['seed']==params['noise_seed']
    assert n==model['decisions']==len(records) and k==params['K']
    assert model['terms']==TERMS and len(model['pairs'])==803
    assert len(model['audit'])==n and all(a['before']==a['after'] for a in model['audit'])
    equal([r['before']['tick'] for r in model['audit']],d['tick'])
    equal([r['phase'] for r in model['audit']],d['stage'])
    equal(d['tick'],[r['tick'] for r in records])
    equal(d['stage'],[r['phase'] for r in records])
    idx = d['tick']-1440
    equal(d['start'],motion['tip'][idx])
    equal(d['start_j'],motion['j'][idx])
    equal(d['start_gap'],motion['gap'][idx])
    equal(d['grasp'],motion['ids'][idx,:d['grasp'].shape[1]])
    assert np.all(d['grasp']>=0)
    tcp = d['start']
    near(d['local']@tcp[:,:3,:3].transpose(0,2,1)+tcp[:,None,:3,3],
         motion['held_xyz'][idx,:d['grasp'].shape[1]],rtol=0.,atol=2.e-6)
    rng = np.random.default_rng(params['noise_seed'])
    shape = (n,k//2 if params['antithetic'] else k,h,3)
    baseline = rng.normal(0.,params['sigma_m'],shape)
    draws = np.concatenate([baseline,-baseline],1) if params['antithetic'] else baseline
    near(d['noise'][:,:k],draws,rtol=0.,atol=2.e-17)
    equal(d['noise'][:,k],0.)
    denom = np.array([masks[reg+'_covered'][0].sum() for reg in PARTS])
    equal(denom,model['denominators'])
    valid = d['error']==0
    equal(np.isfinite(d['cost']),valid)
    equal(d['failed_at']==0,valid)
    assert (d['completed'][valid]==25).all() and d['ok'][valid].all()
    assert np.isin(d['error'],np.arange(len(model['errors']))).all()
    phase = np.array(model['phases'])[d['phase']]
    held = np.isin(phase,ORDER)
    open_phase = np.isin(phase,('let_go','release'))
    equal(d['applied'][held],d['noise'][held])
    equal(d['applied'][open_phase],0.)
    assert not np.any(np.diff(held[valid].astype(int),axis=1)>0)
    equal(d['unbind'][valid],open_phase[valid]&~np.roll(open_phase[valid],1,axis=1))
    near(d['delta'][:,:,0][valid],(d['prior'][:,None,:]+d['applied'][:,:,0])[valid],atol=1.e-7,rtol=0.)
    cov = d['covered']/9400.
    loss = (d['lost']/np.where(denom,denom,np.inf)).max(-1)
    assert (cov[valid]>=0).all() and (cov[valid]<=1).all()
    assert (loss[valid]>=0).all() and (loss[valid]<=1).all()
    return_ = np.isin(d['stage'],ORDER[3:])
    target = np.where(return_[:,None,None],1-cov,cov)
    eps = np.linalg.norm(d['applied'],axis=-1)**2/(3*params['scale_m']**2)
    drift = np.linalg.norm(d['drift'],axis=-1)**2/params['drift_scale_m']**2
    stretch = (np.maximum(0,d['peak']-params['stretch_knee'])/params['stretch_scale'])**2
    weights = np.asarray([params['weight'][key] for key in TERMS])
    coeff = np.array(params['discount'])/sum(params['discount'])
    term = np.stack([target,loss,eps,drift,stretch],-1)*weights*coeff[None,None,:,None]
    term[~d['ok']] = np.nan
    near(d['terms'],term,atol=1.e-13,rtol=1.e-11)
    cost = term.sum((-1,-2))
    cost[~valid] = np.nan
    near(cost,d['cost'],atol=1.e-12,rtol=1.e-11)
    assert row['sampled']==n*k and row['valid']==valid[:,:k].sum()
    for c,name in enumerate(model['errors']):
        assert row['candidates_'+name]==(d['error'][:,:k]==c).sum()
    times = table(folder/'commands.csv')
    candidates = table(folder/'candidates.csv')
    assert len(times)==n and len(candidates)==n*(k+2)
    for i in range(n):
        w = np.zeros(k)
        active = valid[i,:k]
        v = cost[i,:k][active]
        if len(v):
            w[active] = np.exp((v.min()-v)/params['temperature'])
            w /= w.sum()
        near(d['weight'][i],w,atol=1.e-12,rtol=1.e-10)
        mix = np.sum(w[:,None,None]*d['applied'][i,:k],axis=0)
        near(mix,d['weighted'][i],atol=1.e-13,rtol=0.)
        reason = ''
        if not len(v):
            reason = 'no_valid'
        elif np.ptp(v)<=params['tie']:
            reason = 'no_contrast'
        elif d['failed_at'][i,-1]==1 or not d['ok'][i,-1,0]:
            reason = 'mix_'+model['errors'][d['error'][i,-1]]
        assert reason==d['reason'][i]==times[i]['fallback_reason']
        assert bool(d['failed'][i])==(d['first_fail'][i]==1)
        if not d['failed'][i]:
            assert not d['first_hits'][i]
            delta = motion['tip'][idx[i]+5,:3,3]-tcp[i,:3,3]
            near(d['proposed'][i],delta,atol=1.e-11,rtol=0.)
            near(delta,d['prior'][i]+(0. if reason else mix[0]),atol=1.e-7,rtol=0.)
            near(delta,[float(times[i]['achieved_'+k+'_m']) for k in 'xyz'],atol=1.e-11)
            near(d['prior_pose'][i,:3,:3],motion['tip'][idx[i]+5,:3,:3],atol=1.e-7,rtol=0.)
            near(d['prior_j'][i,:4],motion['j'][idx[i]+5,:4],atol=1.e-10,rtol=0.)
            if not reason:
                near(motion['j'][idx[i]+5],d['j'][i,-1,0],atol=1.e-9,rtol=0.)
        for j in range(k+2):
            sample = candidates[i*(k+2)+j]
            assert int(sample['tick'])==d['tick'][i] and int(sample['lane'])==j
            assert sample['status']==model['errors'][d['error'][i,j]]
            if valid[i,j]:
                assert abs(float(sample['J'])-cost[i,j])<1.e-10
                assert abs(sum(float(sample['J_'+name]) for name in TERMS)-cost[i,j])<1.e-10
            else:
                assert not sample['J']
            if j<k:
                assert abs(float(sample['weight'])-w[j])<1.e-10
            else:
                assert not sample['weight']
    issued = ~d['failed']
    assert row['failures']==np.sum(~issued) and row['fallbacks']==np.sum(issued&(d['reason']!=''))
    delta = 1000*np.linalg.norm((d['proposed']-d['prior'])[issued],axis=1)
    assert (delta>row['changed_threshold_mm']).sum()==row['changed']
    if len(delta):
        near([delta.mean(),np.median(delta),np.percentile(delta,95),delta.max()],
             [row[k+'_change_mm'] for k in ('mean','median','p95','max')])
    if (folder/'sample.npz').is_file():
        sample = load(folder/'sample.npz')
        if raw:
            predicted = np.load(raw/'predicted_q.npy',mmap_mode='r')
        for q,sub in zip(sample['q'],sample['indices']):
            key = tuple(sub)
            if raw:
                equal(q,predicted[key])
            tri = q[mesh['faces']].astype(float)
            assert d['covered'][key]==np.isfinite(grids['right_calf'].gaps(tri)).sum()
            for x,name in enumerate(PARTS):
                seen = np.isfinite(grids[name].gaps(tri))
                assert (masks[name+'_covered'][0]&~seen).sum()==d['lost'][key][x]
            f = mesh['faces']
            v = f[np.isin(f,d['grasp'][key[0]]).any(axis=1)]
            e = np.unique(np.sort(np.concatenate([v[:,[0,1]],v[:,[1,2]],v[:,[0,2]]]),1),axis=0)
            length = lambda z:np.linalg.norm(np.diff(z[e].astype(float),axis=1),axis=-1)
            ratio = length(q)/length(mesh['rest'])
            near([ratio.max(),np.percentile(ratio,99)],[d['peak'][key],d['p99'][key]])
    replay = read(folder/'reorder.json')
    second = load(folder/'reorder.npz')
    equal(second['tick'],d['tick'])
    equal(sorted(replay['order']),np.arange(k))
    assert replay['warm_tick']==d['tick'][0] and replay['rounds']==len(d['tick'])
    same = second['source']==second['reordered']
    assert row['replay_identical']==replay['identical']==same.sum()==n
    assert replay['changed_validity']==0 and not np.any(second['delta_mm'])
    equal(second['valid'],d['error'][:,:k]==0)
    assert row['replay_max_mm']==replay['max_mm']==second['max_mm'].max()
    equal(second['weight'][same],d['weight'][same])
    equal(second['cost'][same],d['cost'][same,:k])
    equal(second['mix'][same],d['weighted'][same,0])
    assert row['replay_weight_max_delta']==replay['weight_max_change']==second['weight_max_change'].max()
    if raw:
        buffer = np.load(raw/'predicted_q.npy',mmap_mode='r')
        for q,hash_ in zip(buffer,second['source']):
            assert hashlib.sha256(q.tobytes()).hexdigest()==hash_
    return d


def member(root,case,mode,row,grids,ref,raw_root,params):
    path = root/case/mode
    motion,contacts,m,series,mesh = [load(path/(f+'.npz')) for f in ('motion','contacts','masks','coverage','mesh')]
    cfg,states,result,scores,events,cond,times = [read(path/(f+'.json')) for f in
          ('config','states','result','scores','events','condition','timing')]
    shift = row['y_mm']
    assert NAMES[shift]==case and row['group']==mode and row['case']==case
    assert cond['params']==params and cond['seed']==params['noise_seed'] and cond['mode']==mode
    assert shift==cond['shift']==events[0]['shift_mm']==result['shift_mm']
    assert events[0]['tick']==1440 and events[0]['n']==1891
    assert sum(e['event']=='reset' for e in events)==1
    expected = read(REPO/'m4/config.json')
    expected['blanket']['center'][1] += shift*.001
    assert expected==cfg and cfg['settling']['window']==60 and cfg['settling']['timeout']==1440
    for k in ('near','far','foot','head','pinned','faces'):
        equal(mesh[k],ref[k])
    if not shift:
        assert abs(m['q'][0]-ref['q']).max()<1.e-5
    raw = None
    if raw_root:
        raw = load(raw_root/case/mode/'raw.npz')
        raw['folder'] = raw_root/case/mode
        for k,value in motion.items():
            equal(value,raw[k])
        equal(raw['q'][contacts['tick']-1440],contacts['q'])
        equal(raw['v'][0],contacts['v0'])
        t,i = np.where(motion['ids']>=0)
        equal(raw['q'][t,motion['ids'][t,i]],motion['held_xyz'][t,i])
    assert series['total']==9400 and series['count'].min()>=0 and series['count'].max()<=9400
    equal(series['tick'],motion['tick'])
    assert result['last']==motion['tick'][-1]==row['last']
    geometry = dict(zip(contacts['tick'],contacts['q']))
    for t,q in zip(m['tick'],m['q']):
        equal(geometry[t],q)
    m5.projections(m,scores,states,grids,mesh['faces'],series)
    m5.windows(path,states,motion,raw)
    closed,released = m5.bindings(motion,events,geometry,ref,states)
    assert closed==result['closed'] and released==result['released']==row['releases']
    assert sum(bool(ids) for ids in closed)==row['pinches']
    ok = m5.dynamics(path,motion)
    h = load(path/'intersections.npz')
    t,p = np.where(h['first_face']>=0)
    assert len(np.unique(t))==row['hit_steps']
    if len(t):
        w = load(path/'witness.npz')
        equal(w['tick'],h['tick'][t])
        equal(w['pair'],p)
        equal(w['face1'],h['first_face'][t,p])
        good = w['face0']>=0
        assert row['strict_crossings']==good.sum()
        tri = w['vertices'][good]
        coeff = w['barycentric'][good]
        assert (coeff>=0).all()
        near(coeff.sum(2),1.,atol=1.e-13)
        xyz = np.einsum('nijk,nij->nik',tri,coeff)
        near(xyz[:,0],xyz[:,1],rtol=0,atol=1.e-11)
        assert np.all((coeff==0).sum(axis=(1,2))==1)
        for faces,bary in zip(tri,coeff):
            i = int((bary[1]==0).any())
            s = faces[i][bary[i]>0]
            a,b,c = faces[1-i]
            v = (s-a)@np.cross(b-a,c-a)
            assert v[0]*v[1]<0
    ok = bool(ok and all(s['stable'] for s in states.values()) and
              not any(s['face']['covered'] for s in scores.values()) and
              not any(e['event']=='stopped' for e in events))
    local(path,row,mesh,events,raw,motion)
    timing(times,row)
    losses = []
    for stage,entry in scores.items():
        a = entry['right_calf']
        assert row[stage]==a['fraction'] and row[stage+'_tick']==states[stage]['tick']
        assert row[stage+'_stable']==states[stage]['stable']
        assert row.get(stage+'_p95_mm')==a.get('p95_mm')
        if stage!='S0':
            values = []
            for part in PARTS:
                loss = entry[part]['exposed']
                assert row[stage+'_'+part]==loss
                if loss is not None:
                    losses.append(loss)
                    values.append(loss)
            assert row[stage+'_max_loss']==max(values)
    assert row.get('max_loss')==max(losses,default=None)
    ok = bool(ok and len(closed)==released==2 and all(closed) and
              row['S0']>=.90 and row.get('S1',1.)<=.20 and row.get('S2',0.)>=.90 and
              max(losses,default=0.)<=.10)
    if 'S2' in states:
        near(motion['j'][0],motion['j'][-1],atol=1.e-11)
        assert motion['gap'][0]==motion['gap'][-1] and not motion['count'][-1]
    assert result['passed']==ok==(not result['reasons'])
    assert row['started']==states['S0']['stable']
    assert row['status']==('startup_timeout' if not row['started'] else ('pass' if ok else 'failure'))
    if not row['started']:
        a = load(path/'timeout.npz')
        equal(a['tick'],np.arange(1380,1441))
        equal(a['xyz'][-1],m['q'][0,int(a['material'])])
        near(np.linalg.norm(np.ptp(a['xyz'],axis=0))*1000,states['S0']['window']['max_extent_mm'])
        assert not closed and not times and len(motion['tick'])==1
    triggers = []
    for e in events:
        if e['event']=='spread_check':
            i = e['tick']-1440
            near(e['fraction'],series['count'][i]/9400.,atol=1.e-13)
            if e['fraction']>=.987 and motion['tip'][i,0,3]>.690:
                triggers.append(e['tick'])
    if len(closed)==2 and released==2:
        end = [e['tick'] for e in events if e['event']=='release'][-1]
        if triggers:
            assert min(triggers)==end
        else:
            assert (motion['phase']=='drape').sum()==5*27
    controls = motion['phase'][1::5]
    active = np.isin(controls,ORDER)
    done = [r for r in times if r['tick']<row['last']]
    equal([r['tick'] for r in done],motion['tick'][0:-1:5][active])
    equal([r['phase'] for r in done],controls[active])
    dec = {}
    if mode=='B' and times:
        dec = costs(path,params,m,motion,times,row,grids,mesh,raw_root/case/mode if raw_root else None)
    else:
        assert not (path/'decisions.npz').exists()
    return motion,m,contacts,times,dec


def executed(folder,motion,times):
    if len(motion['tick'])==1:
        assert not (folder/'executed.csv').exists()
        return
    rows = table(folder/'executed.csv')
    stops = np.arange(5,len(motion['tick']),5)
    assert len(rows)==len(stops)
    equal(np.array([r['tick'] for r in rows],int),motion['tick'][stops-5])
    equal(np.array([r['end'] for r in rows],int),motion['tick'][stops])
    equal([r['phase'] for r in rows],motion['phase'][stops])
    decision = [r for r in rows if r['decision']=='True']
    equal(np.array([r['tick'] for r in decision],int),[r['tick'] for r in times])
    near([float(r['total_ms']) for r in decision],[r['total_ms'] for r in times])
    count = load(folder/'coverage.npz')['count']
    equal(np.array([r['end_covered'] for r in rows],int),count[stops])
    equal(np.array([r['start_covered'] for r in rows],int),count[stops-5])
    j = ['torso_'+str(i+1) for i in range(4)]+['right_'+str(i+1) for i in range(7)]
    near(np.array([[r[k] for k in j] for r in rows],float),motion['j'][stops],atol=1e-12,rtol=1e-12)
    delta = np.array([[r['achieved_'+k+'_m'] for k in 'xyz'] for r in rows],float)
    near(delta,motion['tip'][stops,:3,3]-motion['tip'][stops-5,:3,3],atol=1.e-12)


def check_capture(folder,rows,motion,raw):
    events = read(folder/'events.json')
    edge = next((e['selected'] for e in events if e['event']=='rescan'),None)
    contacts = [r for r in events if r['event']=='close']
    if not edge or len(contacts)<2:
        assert not rows
        return
    close = contacts[1]
    e = edge['i']
    q = load(folder/'capture.npz')
    idx = q['tick']-1440
    equal(q['tick'],np.arange(close['tick']-5,close['tick']+1))
    for key in ('tip','gap'):
        equal(q[key],motion[key][idx])
    if raw:
        with np.load(raw/folder.parent.name/folder.name/'raw.npz') as original:
            equal(q['q'],original['q'][idx])
    assert len(rows)==6
    for i,r in enumerate(rows):
        assert r['tick']==q['tick'][i] and r['edge']==e and r['offset']==i-5
        near(r['aperture_mm'],1000*q['gap'][i])
        t = q['tip'][i]
        v = (t[:3,:3].T@(q['q'][i]-t[:3,3]).T).T*1000
        a,b = v[e:e+2]
        clipped = np.maximum(abs(v-[0,0,-6])-[9,2,6],0.)
        distances = np.sqrt(np.sum(clipped**2,axis=1))
        near(distances.min(),r['vertex_distance_mm'],atol=1.e-10)
        assert r['nearest_id']==distances.argmin()
        assert r['spans_both']==(min(a[0],b[0])<=-8 and max(a[0],b[0])>=8)
        if r['spans_both']:
            margin = []
            for name,x in (('minus',-8),('plus',8)):
                p = ((b[0]-x)*a+(x-a[0])*b)/(b[0]-a[0])
                near(p[1:],[r[name+'_y_mm'],r[name+'_z_mm']],atol=1.e-9)
                margin.extend([2-abs(p[1]),6-abs(p[2]+6)])
            near(r['margin_mm'],min(margin),atol=1.e-9)
            assert r['both_in_closed_slot']==(min(margin)>=0)
        if i<5:
            assert not r['capture'] and not r['bound']
        else:
            assert r['capture']==close['method'] and r['bound']==' '.join(map(str,close['ids']))


def verify_fork_raw(folder,source,trace,x,focus,replay,ok):
    # All 120 Hz fields. Reassemble a compact branch in memory, using the B
    # prefix only up to (not including) the duplicate sample at the fork.
    path = folder/('raw.npz' if focus else 'suffix.npz')
    trajectory = load(path)
    assert trajectory.keys()==source.keys()
    for k,a in trajectory.items():
        if focus:
            equal(a[:x+1],source[k][:x+1],err_msg=k)
        else:
            equal(a[0],source[k][x],err_msg=k)
            a = np.concatenate((source[k][:x].astype(a.dtype,copy=False),a))
            trajectory[k] = a
        if replay:
            equal(a,source[k][:len(a)],err_msg='Final MPPI step: '+k)
        if k in ('q','v'):
            equal(a[trace['marks']-1440],trace[k])
        elif k in trace:
            equal(a[x:],trace[k])
    equal(trajectory['q'][trace['release_ticks']-1440],trace['release_q'])
    trajectory['folder'] = folder
    m5.windows(folder,read(folder/'states.json'),trajectory,trajectory)
    motion_ok = m5.dynamics(folder,trajectory)
    if ok:
        assert motion_ok
    i = x+25
    equal(trajectory['q'][i:i+1],trace['forecast_q'])
    return tuple(hashlib.sha256(np.ascontiguousarray(trajectory[k])).digest() for k in ('q','v'))


def fork_release(folder,label,r,s,t,grids,ref,masks):
    events = read(folder/'events.json')
    releases = [e['tick'] for e in events if e['event']=='release']
    k = int(r['state'][-1])-1
    at = releases[k] if len(releases)>k else None
    assert r['forecast_tick']==r['tick']+25
    assert len(t['forecast_q'])==int(t['tick'][-1]>=r['forecast_tick'])
    n = None
    if len(t['forecast_q']):
        geom = t['forecast_q'][0][ref['faces']].astype(float)
        n = int(np.isfinite(grids['right_calf'].gaps(geom)).sum())
        losses = []
        for k in PARTS:
            old = masks[k+'_covered'][0]
            if old.any():
                new = np.isfinite(grids[k].gaps(geom))
                losses.append((~new&old).sum()/old.sum())
        near(r[label+'_at_forecast_max_loss'],max(losses,default=0.))
    assert r[label+'_at_forecast_points']==n
    assert r[label+'_at_forecast_C']==(n/9400. if n is not None else None)
    assert at==r[label+'_R']
    assert r[label+'_R_shift']==(None if at is None else at-r['release'])
    marks = [at+dt for dt in (0,25) if at is not None and at+dt<=t['tick'][-1]]
    equal(t['release_ticks'],marks)
    if at is not None:
        j = at-r['tick']
        assert 0<=j<len(t['tick']) and t['ids'][j,0]>=0
        if j+1<len(t['tick']):
            assert t['ids'][j+1,0]<0
    for i,name in enumerate(('release_points','after25_points')):
        count = None
        if i<len(marks):
            tri = t['release_q'][i][ref['faces']].astype(float)
            count = int(np.isfinite(grids['right_calf'].gaps(tri)).sum())
        assert s[name]==count==r[label+'_'+name]
        assert r[label+'_'+name+'_C']==(count/9400. if count is not None else None)


def verify_effects(r,d,folder,root):
    # Check the example selector against the recorded online pair, before
    # considering either intervention's result. Derive all signs from fractions.
    j = r['row']
    case,state = r['case'],r['state']
    sign = 1 if state=='S1' else -1
    stage = int(state[-1])-1
    src = root/case
    actual_r = [e['tick'] for e in read(src/'B/events.json') if e['event']=='release'][stage]
    assert r['release']==actual_r and r['offset']==r['tick']-actual_r
    assert r['offset'] in (-25,-20,-15,-10,-5)
    pick = read(folder/'choice.json')['chosen']
    assert all(r[k]==v for k,v in pick.items())
    records = read(folder/'fork_pair.json')
    for label,s in records.items():
        assert s['selection']==pick and s['corrected']==(label=='mppi_first')
    C = d['covered'][j,-2:,-1]/9400.
    denom = np.array(read(src/'B/planner.json')['denominators'])
    L = (d['lost'][j,-2:,-1]/np.where(denom,denom,np.inf)).max(1)
    delta = (C[1]-C[0])*sign
    loss = L[1]-L[0]
    near([r['predicted_rule_C'],r['predicted_mppi_C']],C,atol=1.e-14)
    near([r['delta_target'],r['delta_loss']],[delta,loss],atol=1.e-14)
    a,b = [read(src/k/'scores.json').get(state) for k in 'AB']
    priority = 2 if delta<0 else (1 if loss<0 else 0)
    if a and b:
        largest = lambda s:max(s[k]['exposed'] or 0 for k in PARTS)
        worse = sign*(b['right_calf']['fraction']-a['right_calf']['fraction'])>0
        if (delta<0 and worse) or (loss<0 and largest(b)>largest(a)):
            priority = 3
    assert r['priority']==priority
    if not (r.get('rule_first_stable') and r.get('mppi_first_stable')):
        assert 'mppi_minus_rule_settled' not in r
        return
    change_c = r['mppi_first_settled']-r['rule_first_settled']
    change_l = r['mppi_first_max_loss']-r['rule_first_max_loss']
    equal([r['mppi_minus_rule_settled'],r['mppi_minus_rule_max_loss']],[change_c,change_l])
    assert r['reversal_C']==bool(delta<0 and sign*change_c>0)
    assert r['reversal_loss']==bool(loss<0 and change_l>0)
    if not (r['single_rule_code'] or r['single_mppi_code']):
        dc = r['single_mppi_C']-r['single_rule_C']
        dl = r['single_mppi_max_loss']-r['single_rule_max_loss']
        equal([r['single_delta_C'],r['single_delta_loss']],[dc,dl])
        assert r['single_reversal_C']==(dc*sign<0 and change_c*sign>0)
        assert r['single_reversal_loss']==(dl<0 and change_l>0)


def diag(root,case,rows,grids,ref,data,raw=None):
    for group in 'AB':
        path = root/'diagnostics'/case/group
        if not (path/'forecast.json').exists():
            assert not any(r['event']=='release' for r in read(root/case/group/'events.json'))
            continue
        q = load(path/'forecast.npz')
        count = load(root/case/group/'coverage.npz')['count']
        ref_state = read(root/case/group/'states.json')
        dec = data[group][-1]
        records = [r for r in rows['release'] if r['case']==case and r['group']==group]
        assert len(records)==len(read(path/'forecast.json'))
        for r in records:
            assert r['end']==r['release']+r['offset']+25
            assert r['start']==r['end']-25 and r['offset'] in (-25,-5,0)
            i = r['release']-1440
            assert r['release_count']==count[i] and r['after25']==count[i+25]
            assert r['actual']==count[r['end']-1440]
            key = r['state']
            if key in ref_state:
                assert r['end_count']==ref_state[key]['target']['covered']
            tri = q[key+'_'+str(r['offset'])][ref['faces']].astype(float)
            assert r['predicted']==np.isfinite(grids['right_calf'].gaps(tri)).sum()
            for name,j in [('reference',-2),('mixed',-1)]:
                if 'online_'+name in r:
                    k, = np.flatnonzero(dec['tick']==r['start'])
                    assert r['online_'+name]==dec['covered'][k,j,-1]
                    equal(r['online_'+name+'_first_C'],dec['covered'][k,j,0]/9400.)
                    near(r['online_'+name+'_first_x_m'],dec['tips'][k,j,0,0,3],atol=1.e-12)
                    rel = np.flatnonzero(dec['unbind'][k,j])
                    assert bool(len(rel))==r['online_'+name+'_released']
                    if len(rel):
                        assert r['online_'+name+'_R']==r['start']+5*rel[0]
                        assert r['online_'+name+'_R_delta']==r['online_'+name+'_R']-r['release']
    dec = data['B'][-1]
    if dec:
        releases = [r['tick'] for r in read(root/case/'B/events.json') if r['event']=='release']
        for key,tick in zip(('S1','S2'),releases):
            eligible = (dec['tick']>=tick-25)&(dec['tick']<tick)&~dec['failed']&(dec['reason']=='')
            eligible &= (dec['error'][:,-2:]==0).all(1)&(np.linalg.norm(dec['weighted'][:,0],axis=-1)>=1.e-10)
            chosen = [r for r in rows['branches'] if r['case']==case and r['state']==key]
            equal([r['tick'] for r in chosen],dec['tick'][eligible])
            if chosen:
                assert sum(bool(r['focus']) for r in chosen)==1
                assert max(chosen,key=lambda r:(r['priority'],r['tick']))['focus']
    previous = None
    if raw and dec:
        source = load(raw/case/'B/raw.npz')
    for r in rows['branches']:
        if r['case']!=case:
            continue
        key = r['state']
        folder = root/'diagnostics'/case/key
        if not r['focus']:
            folder = folder/('t'+str(r['tick']))
        fork = read(folder/'fork_pair.json')
        a,b = fork['rule_first'],fork['mppi_first']
        assert a['prefix_state']==b['prefix_state']
        full = [x['buffer_hashes'] for x in (a,b)]
        assert r['raw_slots_equal']==(full[0]['aggregate']==full[1]['aggregate'])
        assert r['active_equal']
        live = [load(folder/k/'active.npz') for k in ('rule_first','mppi_first')]
        for field,digest in a['prefix_state']['contact'].items():
            equal(live[0][field],live[1][field])
            assert contact_digest(live[0][field])==digest
        assert len(live[0]['mesh_keys'])==r['active_count']==a['prefix_state']['active_count']
        assert r['tick']==a['prefix_state']['tick'] and -25<=r['offset']<=-5
        m,masks,at,times,d = data['B']
        j = r['row']
        assert d['tick'][j]==r['tick'] and not d['failed'][j] and not d['reason'][j]
        equal([r['reference_points'],r['mixed_points']],d['covered'][j,-2:,-1])
        verify_effects(r,d,folder,root)
        single = load(folder/'single_move.npz')
        equal(single['noise'][0],0.)
        equal(single['noise'][1,0],d['weighted'][j,0])
        equal(single['noise'][1,1:],0.)
        equal(single['covered'][0],d['covered'][j,-2])
        equal(single['covered'][1,0],d['covered'][j,-1,0])
        equal(single['error'],[r['single_rule_code'],r['single_mppi_code']])
        for i,label in enumerate(('rule','mppi')):
            if single['ok'][i,-1]:
                geom = single['q'][i,-1][ref['faces']].astype(float)
                value = np.isfinite(grids['right_calf'].gaps(geom)).sum()
                assert single['covered'][i,-1]==value and r['single_'+label+'_C']==value/9400.
                loss = []
                for part in PARTS:
                    new = np.isfinite(grids[part].gaps(geom))
                    old = masks[part+'_covered'][0]
                    loss.append((old&~new).sum()/old.sum())
                near(max(loss),r['single_'+label+'_max_loss'])
        traces = []
        for label,s in fork.items():
            t = load(folder/label/'trace.npz')
            traces.append(t)
            x = r['tick']-1440
            equal(t['j'][0],m['j'][x])
            equal(t['tip'][0],m['tip'][x])
            eps = 0 if label=='rule_first' else d['weighted'][j,0]
            near(t['tip'][5,:3,3]-t['tip'][0,:3,3],d['prior'][j]+eps,atol=1.e-7,rtol=0.)
            equal(t['q'][0],masks['q'][0])
            if not r['focus']:
                prefix = read(folder/label/'prefix.json')
                assert prefix['tick']==r['tick']==prefix['start']+1440
                assert prefix['source_sha256']==read(root/'raw_sha256.json')[case+'/B/raw.npz']
            assert t['tick'][0]==r['tick']
            equal(t['tick'],np.arange(t['tick'][0],t['tick'][-1]+1))
            branch = folder/label
            assert read(branch/'states.json').get(key)==s['state']
            assert read(branch/'scores.json').get(key)==s['score']
            assert r[label+'_reason']==' | '.join(s['reasons'])
            fork_release(branch,label,r,s,t,grids,ref,masks)
            replay = label=='mppi_first' and r['offset']==-5
            if replay:
                # This is the final online correction before release. No further
                # MPPI step intervenes before the saved original S1 or S2.
                stop = int(key[-1])
                assert t['tick'][-1]==masks['tick'][stop]
                equal(t['q'][-1],masks['q'][stop])
                for name in ('tick','j','tip','ids','phase','gap'):
                    equal(t[name],m[name][x:x+len(t['tick'])])
            digest = None
            if raw:
                digest = verify_fork_raw(raw/branch.relative_to(root),source,t,x,r['focus'],replay,not s['reasons'])
            # Keeping the B action at t followed by the prior should reproduce the
            # fork which follows B to t+5 and switches to the prior there.
            if label=='rule_first' and previous and previous[:2]==(key,r['tick']-5):
                _,_,trace,old,old_digest = previous
                equal(trace['q'][-1],t['q'][-1])
                equal(trace['v'][-1],t['v'][-1])
                for name in ('tick','j','tip','ids','phase','gap'):
                    equal(trace[name][5:],t[name])
                assert old['state']==s['state'] and old['score']==s['score']
                assert old_digest==digest
            elif label=='mppi_first':
                previous = (key,r['tick'],t,s,digest)
            if s['state']:
                assert r[label+'_stable']==s['state']['stable']
                tri = t['q'][-1][ref['faces']].astype(float)
                target = np.isfinite(grids['right_calf'].gaps(tri)).sum()
                assert s['score']['right_calf']['covered']==target and r[label+'_settled']==target/9400.
                loss = []
                for part in PARTS:
                    new = np.isfinite(grids[part].gaps(tri))
                    old = masks[part+'_covered'][0]
                    loss.append((old&~new).sum()/old.sum())
                near(max(loss),r[label+'_max_loss'])
                assert t['marks'][-1]==s['state']['tick']==r[label+'_tick']
        for k in ('q','v'):
            equal(traces[0][k][1],traces[1][k][1])
        # After the initial fork, all remaining held reference increments are the same
        # until one of the branches reaches the M5 release threshold.
        a,b = traces
        end = min(next(iter(np.flatnonzero(t['ids'][:,0]<0)),len(t['tick'])) for t in traces)
        if end>6:
            delta = lambda t:np.diff(t['tip'][5:end:5,:3,3],axis=0)
            near(delta(a),delta(b),atol=2.e-7,rtol=0.)


def check_contrast(rows,case,d):
    chosen = [r for r in rows if r['case']==case]
    if not d:
        assert not chosen
        return
    assert len(chosen)==len(d['tick'])
    for i,r in enumerate(chosen):
        w = d['weight'][i]
        active = d['error'][i,:len(w)]==0
        assert r['tick']==d['tick'][i] and r['stage']==d['stage'][i]
        assert r['weighted_first']==(not d['failed'][i] and not d['reason'][i])
        assert active.sum()==r['valid']
        if not r['valid']:
            continue
        q = d['covered'][i,:len(w)][active]
        diff = q.max(0)-q.min(0)
        assert r['peak_point_spread']==diff.max() and r['end_point_spread']==diff[-1]
        c = d['terms'][i,:len(w)][active].sum(axis=1)
        near([r['range_'+k] for k in TERMS],c.max(0)-c.min(0),atol=1.e-13)
        near(r['range_J'],np.ptp(c.sum(axis=1)),atol=1.e-13)
        near(r['effective_n']*np.sum(w*w),1.)
        near(r['max_weight'],w.max())


def verify(root,raw=None):
    params = hashes(root,raw)
    ref = load(REPO/'m4/evidence/S0.npz')
    common = load(root/'regions.npz')
    equal(common['faces'],ref['faces'])
    grids = {k:m5.RayGrid(common[k+'_xyz']) for k in m5.PARTS}
    report = read(root/'report.json')
    for key,rows in report.items():
        saved = table(root/(key+'.csv'))
        assert len(saved)==len(rows)
        for a,b in zip(saved,rows):
            for k,v in b.items():
                assert a[k]==('' if v is None else str(v)),(key,k,a[k],v)
    from horizons6 import chart
    assert (root/'horizons.svg').read_bytes()==chart(report['branches']).encode('utf8')
    runs = report['results']
    assert len(runs)==10 and len(report['pairs'])==5
    times = {k:[] for k in 'AB'}
    for i,(shift,case) in enumerate(NAMES.items()):
        rows = runs[2*i:2*i+2]
        data = {}
        for group,row in zip('AB',rows):
            data[group] = member(root,case,group,row,grids,ref,raw,params)
            capture = [r for r in report['capture'] if r['case']==case and r['group']==group]
            check_capture(root/case/group,capture,data[group][0],raw)
            executed(root/case/group,data[group][0],data[group][3])
            times[group].extend(data[group][3])
        a,b = [data[g] for g in 'AB']
        check_contrast(report['contrast'],case,b[-1])
        info = read(root/case/'pair.json')
        p = report['pairs'][i]
        assert info['same']==all(info['tests'].values())==p['same_S0']
        assert info['started']==[r['started'] for r in rows]
        assert info['comparable']==(info['same'] and all(info['started']))==p['comparable']
        assert p['case']==case and p['A']==rows[0]['status'] and p['B']==rows[1]['status']
        assert p['both_pass']==(p['A']==p['B']=='pass')
        if info['same']:
            for k in ('tick','j','tip','gap','count'):
                equal(a[0][k][0],b[0][k][0])
            for k in ('q','right_calf_gap_m',*(part+'_covered' for part in m5.PARTS)):
                equal(a[1][k][0],b[1][k][0])
            equal(a[2]['v0'],b[2]['v0'])
            assert len(set(info['initial_hash']))==1
        for k,v in p.items():
            if k.startswith('B_minus_A_'):
                name = k[len('B_minus_A_'):]
                u,w = [r.get(name) for r in rows]
                assert p['A_'+name]==u and p['B_'+name]==w
                if v is not None:
                    assert p['comparable']
                    near(v,w-u,rtol=1.e-12,atol=1.e-12)
                if p['both_pass'] and p['comparable']:
                    assert v is not None
                if name=='max_loss' and not all(r.get('S2_stable') for r in rows):
                    assert v is None
        media = root/'media'
        meta = read(media/(case+'.json'))
        ends = [r['last'] for r in rows]
        equal(meta['physics_ticks'],np.arange(1440,max(ends)+1,5))
        equal(meta['stop_ticks'],ends)
        assert int(meta['nb_frames'])==len(meta['physics_ticks'])
        suffix = '_timeout.png' if max(ends)==1440 else '.mp4'
        assert (media/(case+suffix)).stat().st_size>10000
        if suffix=='.mp4':
            assert meta['r_frame_rate']=='24/1' and (meta['width'],meta['height'])==(1920,1080)
        assert (media/(case+'_stages.png')).stat().st_size>10000
        diag(root,case,report,grids,ref,data,raw)
        print(case,'OK',p['A'],p['B'],flush=True)
    for group in 'AB':
        for r in report['timing']:
            if r['group']!=group:
                continue
            stage = r['stage']
            parts = dict(all=ORDER,lift=ORDER[:3],**{'return':ORDER[3:]}).get(stage,(stage,))
            sub = [t for t in times[group] if t['phase'] in parts]
            timing(sub,r)
            near(sum(t['total_ms'] for t in sub)*.001,r['total_s'])
    count = sum(p['comparable'] for p in report['pairs'])
    assert len(report['contrast'])==len(times['B'])
    print('M6 verified.',len(runs),'attempts,',count,'comparable pairs,',
          len(times['B']),'MPPI decisions,',len(report['branches']),'fork pairs,',
          'raw trajectories verified' if raw else 'portable review')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('review',nargs='?',type=Path,default=HERE/'evidence')
    p.add_argument('--raw',type=Path)
    args = p.parse_args()
    verify(args.review,args.raw)
