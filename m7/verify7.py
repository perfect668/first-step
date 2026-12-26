"""Audit the review with Python and NumPy. No simulator, GPU or training library."""
import argparse,csv,importlib.util,json,sys
from pathlib import Path
import numpy as np
from common7 import *
from features7 import IDS,XYZ,Policy,normalization,normalize,forward
from measure7 import outcomes,counts,times,mppi
from trace7 import student,rollout_inputs,verify_mppi
from split7 import build

loader = importlib.util.spec_from_file_location('m6check',BASE/'m6/verify6.py')
m6 = importlib.util.module_from_spec(loader)
loader.loader.exec_module(m6)
m5 = m6.m5
equal,near = np.testing.assert_array_equal,np.testing.assert_allclose


def csvread(p):
    with p.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def similar(x,y):
    if isinstance(x,dict):
        assert set(x)==set(y),(set(x)-set(y),set(y)-set(x))
        for k,v in x.items():
            similar(v,y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y):
            similar(a,b)
    elif isinstance(x,(float,np.floating)):
        near(x,y,rtol=1.e-7,atol=1.e-9)
    else:
        assert x==y,(x,y)


def background(review,raw):
    if not __debug__:
        raise ValueError('Run without -O')
    lock = read(review/'freeze.json')
    old = read(HERE/'base7.json')
    assert lock['parent']==PARENT==read(review/'start.json')['base']['parent']
    assert read(HERE/'split.json')==build()
    assert sha(HERE/'split.json')==read(review/'start.json')['base']['split']
    assert sha(HERE/'base7.json')==read(review/'start.json')['base']['prior']
    assert params()==lock['engine']
    for base,known in [(BASE,old),(HERE,lock['code'])]:
        for k,h in known.items():
            assert sha(base/k)==h,k
    rawhash = read(review/'raw_sha256.json')
    for k,v in lock['inputs'].items():
        assert rawhash[k]==v,k
    assert rawhash['freeze.json']==sha(review/'freeze.json')
    for k in ('dataset.json','teacher_probe.json','start.json','environment.txt','formal/runs.json'):
        assert rawhash[k]==sha(review/k)
    assert not any('m9_' in k for k in rawhash)
    if raw:
        for k,h in rawhash.items():
            assert sha(raw/k)==h,k
    print('BASE',len(old),'LOCK',len(lock['code']),'SERVER INDEX',len(rawhash))
    return lock,rawhash


def initial(review,lock):
    init = csvread(review/'initial.csv')
    points = load(review/'S0.npz')
    q,v = points['q'],points['v']
    ids = points['names'].tolist()
    data = read(review/'dataset.json')
    assert ids==data['train']+data['validation']+lock['keys']
    assert ids==[x['case'] if 'case' in x else x['id'] for x in init]
    assert len(ids)==len(set(ids)) and len(lock['keys'])==6 and len(data['validation'])==4
    assert len(data['train']) in (24,32,40,48)
    assert len(set(x['q'] for x in init))==len(ids)
    assert len({x['topology'] for x in init})==len({x['static'] for x in init})==1
    assert sum(r['split']=='reserve_M9' for r in scenes())==20
    for i,k in enumerate(ids):
        rec = spec(k)
        assert rec['split']==init[i]['split']
        assert init[i]['q']==digest(q[i]) and init[i]['v']==digest(v[i])
        assert float(init[i]['length_max_m'])<3.e-7 and float(init[i]['rest_max_m'])<2.e-7
        if k in lock['keys']:
            assert rec['split']=='comparison'
        else:
            assert lock['previous'][k]==digest(q[i])
    a = dict(zip(ids,q))
    for n in ('standard','minus10','minus20','plus10','plus20'):
        src = BASE/'m6/evidence'/n/'A/masks.npz'
        a['m6_'+n] = load(src)['q'][0]
    distances = csvread(review/'distances.csv')
    assert len(distances)==len(ids)*(len(ids)-1)//2+len(ids)*5
    duplicates = []
    for row in distances:
        l,r = row['left'],row['right']
        span = np.linalg.norm(a[l].astype(float)-a[r],axis=1)*1000.
        near([span.max(),np.sqrt(np.mean(span**2)),np.median(span)],
             [float(row[k]) for k in ('max_mm','rms_mm','median_mm')],rtol=1.e-10)
        if span.max()==0.:
            duplicates.append((l,r))
    assert duplicates==[('tr00','m6_standard'),('tr01','m6_minus10'),('tr02','m6_minus20')]
    print('UNIQUE STARTS',len(ids),'M6 matches (train only)',duplicates)
    return {k:(x,y) for k,x,y in zip(ids,q,v)}


def check_labels(d):
    z = load(d/'labels.npz')
    t = load(d/'train.npz')
    issue = np.isfinite(z['issued']).all(1)
    good = z['valid']&issue
    assert len(t['x'])==good.sum()==read(d/'summary.json')['labels']['issued_valid']
    equal(z['issued'][issue],z['student'][issue])
    for k in ('case','phase','tick'):
        equal(t[k],z[k][good])
    equal(t['y'],z['label'][good].astype('f'))
    assert np.isnan(z['label'][~z['valid']]).all()
    assert np.all(z['remaining'][good]<=z['error'][good]+3.e-8)
    err = z['original'][good]-t['x'][:,XYZ:XYZ+3]
    change = .32*err
    change *= np.minimum(1.,.004/np.maximum(np.linalg.norm(change,axis=1),1.e-15))[:,None]
    near(z['label'][good],z['feedforward'][good]+z['ratio'][good,None]*change,atol=5.e-8,rtol=0.)
    print('CORRECTIONS',d.name,'used',good.sum(),'queries',len(good))
    return t


def training(review,models,lock,rawhash):
    folder = review/'development'
    info = read(review/'dataset.json')
    audit = read(review/'teacher_probe.json')
    assert audit['max_m']<2.e-8 and audit['n']==205
    assert len(audit['perturbations'])>=12
    assert all(x['valid'] and x['remaining']<.8*x['error'] for x in audit['perturbations'])
    assert rawhash['teacher/tr00/raw.npz']==read(BASE/'m5/evidence/raw_sha256.json')['main/raw.npz']
    probe = load(folder/'tr00/steps.npz')
    equal(probe['end']-probe['tick'],5)
    equal(probe['command'][:,:3,3]-probe['tip'][:,:3,3],probe['delta'])
    near(probe['actual'],probe['delta'],atol=1.e-7,rtol=0.)
    teacher_rows = csvread(folder/'teacher.csv')
    assert len(teacher_rows)==len(info['train'])+4
    assert sum(r['passed']=='True' for r in teacher_rows if r['split']!='validation')==info['passes']
    for h in range(24,len(info['train']),8):
        assert sum(r['passed']=='True' for r in teacher_rows[:h])<12
    if len(info['train'])<48:
        assert info['passes']>=12
    train0 = load(folder/'train.npz')
    valid = load(folder/'validation.npz')
    assert set(valid['case'])<=set(info['validation'])
    assert not set(valid['case'])&set(info['train'])
    catalog = read(models/'models.json')
    assert lock['selected'] in catalog.values() and lock['ablation'] in catalog.values()
    selection = read(review/'selection.json')
    assert sha(review/'selection.json')==rawhash['selection.json']==lock['inputs']['selection.json']
    assert selection['recipe']==sha(HERE/'config/regularized.json')
    assert selection['protocol']==sha(HERE/'protocol7.json')
    assert selection['closed_loop_validation']==info['validation']
    assert selection['options']=={k:catalog[k] for k in ['online','regular']}
    assert selection['selected']==max(selection['options'],key=lambda k:catalog[k]['rank'])
    assert catalog[selection['selected']]==lock['selected']
    assert sha(review/'retention.json')==rawhash['retention.json']
    retained = read(review/'retention.json')
    assert [z['key'] for z in retained]==info['train']+info['validation']
    for z in retained:
        prefix = 'teacher/'+z['key']+'/'
        assert (prefix+'raw.npz' in rawhash) if z['source']=='raw' else (prefix+'q120.zst' in rawhash)
        if z['source']=='raw':
            assert z['original']==rawhash[prefix+'raw.npz']
    caches = {}
    val_rows = csvread(folder/'validation.csv')
    for name,entry in catalog.items():
        src = folder/name
        config = read(src/'training.json')
        setting = config['settings']
        assert all(h==sha(HERE/k) for k,h in config['code'].items())
        choice = read(src/'choice.json')
        assert choice['best']==entry==max(choice['evaluated'],key=lambda v:v['rank'])
        assert choice['protocol']==sha(HERE/'protocol7.json')
        for item in choice['evaluated']:
            rows = [r for r in val_rows if r['training']==name and int(r['step'])==item['step']]
            assert [r['case'] for r in rows]==info['validation']
            for k in ('passed','effective','uncovered','collision','found','grabbed2'):
                assert sum(r[k]=='True' for r in rows)==item['validation'][k]
            assert item['rank'][:4]==[item['validation'][k]*(1 if k!='collision' else -1)
                                       for k in ('passed','effective','uncovered','collision')]
        datasets = [train0]
        for rd in choice['rounds']:
            if rd not in caches:
                caches[rd] = check_labels(folder/rd)
            datasets.append(caches[rd])
        t = {k:np.concatenate([a[k] for a in datasets]) for k in train0}
        order = load(src/'order.npz')
        for k in ('case','tick','phase','source'):
            equal(order[k],t[k])
        assert set(t['case'])<=set(info['train'])
        assert sha(src/'order.npz')==config['order']
        for observation in config['training']+config['validation']:
            k = observation['id']
            assert observation['s0']==lock['previous'][k]
            path = Path(observation['path']).as_posix()
            if '\\' in path:
                path = path.replace('\\','/')
            prefix = path.split('/'+Path(lock['root']).name+'/',1)[-1]
            for field in ('frames','steps','labels'):
                attr = field+'_sha256'
                if attr in observation:
                    assert rawhash[prefix+'/'+field+'.npz']==observation[attr]
        net = Policy(models/(name+'.npz'))
        assert net.sha==entry['sha256']==rawhash[entry['weight']]
        assert config['n_parameters']==283907 and net.blind==setting['blind']
        norm = normalization(t['x'],setting['blind'],setting['cloth'])
        for k,v in norm.items():
            near(v,net.w[k],rtol=1.e-6,atol=1.e-8)
        rng = np.random.default_rng(setting['seed']+1)
        draw = np.concatenate([rng.choice(np.flatnonzero(np.isin(t['phase'],p)),
                 (setting['steps'],setting['batch']//2),replace=True) for p in (REMOVE,RETURN)],axis=1)
        assert digest(draw)==config['indices']
        pred = forward(valid['x'],net.w)
        err = np.linalg.norm(pred-valid['y'],axis=1)*1000.
        for phase,value in entry['val_error_mm'].items():
            stages = dict(all=STAGES,remove=REMOVE,cover=RETURN).get(phase,[phase])
            near(err[np.isin(valid['phase'],stages)].mean(),value,atol=2.e-4,rtol=0.)
        if setting['blind']:
            ref = read(folder/choice['blind_match']/'training.json')
            for k in ('initial','order','indices','n_parameters','counts','training','validation'):
                assert config[k]==ref[k]
            equal(net.w['gain'][:XYZ],0.)
            x = valid['x'].copy()
            x[:,:XYZ] = 0
            equal(pred,forward(x,net.w))
            assert entry['step']==catalog[choice['blind_match']]['step']
        print('POLICY',name,entry['step'],len(t['x']),'validation',entry['validation']['passed'],'/4')
    return models/(lock['selected']['name']+'.npz')


def projection(review):
    for name in ('proposed','oblique'):
        p = review/'alignment'/name
        info = read(p/'projection.json')
        data = load(p/'geometry.npz')
        K,E,f = (data[k] for k in ('K','E','faces'))
        equal(K,info['K'])
        equal(E,info['world_to_camera'])
        near(E[:,:3]@E[:,:3].T,np.eye(3),atol=1.e-12)
        assert info['frames']==read(review/'development/tr00/record.json')['frames_sha256']
        for r in info['rows']:
            stem = f"{r['tick']:05d}"
            assert sha(p/(stem+'.png'))==r['rgb'] and sha(p/(stem+'.npz'))==r['data']
            z = load(p/(stem+'.npz'))
            assert z['tick']==r['tick']==1440+5*z['frame']
            y,x = np.nonzero(z['face']>=0)
            assert len(y)==r['pixels'] and len(y)>0
            tri = z['q'][f[z['face'][y,x]]].astype(float)@E[:,:3].T+E[:,3]
            a,b,c = tri.transpose(1,0,2)
            d = np.c_[x,y,np.ones(len(y))]@np.linalg.inv(K).T
            n = np.cross(b-a,c-a)
            expected = (n*a).sum(1)/(n*d).sum(1)
            err = np.abs(z['depth'][y,x]-expected)*1000
            near(np.percentile(err,99),r['p99_abs_mm'],atol=2.e-7)
            assert np.percentile(err,99)<.1 and r['max_outside_px']<.03
        print('CAMERA',name,len(info['rows']),'control frames')


def example_scores(path,d,piece,grids,raw):
    # Recompute endpoint geometry on both example sweeps, including one
    # positive and one negative candidate, the reference and the mix.
    mesh,states = load(path/'mesh.npz'),load(path/'masks.npz')
    faces = mesh['faces']
    hand = load(path/'motion.npz')
    for i,q in zip(piece['rows'],piece['full']):
        equal(q[8][:,IDS],piece['forecast'][i])
        t = d['tick'][i]-1440
        mat = hand['ids'][t,:hand['count'][t]]
        tri = faces[np.isin(faces,mat).any(1)]
        v,w = np.unique(np.sort(np.r_[tri[:,:2],tri[:,1:],tri[:,::2]],1),axis=0).T
        pts = mesh['rest'].astype(float)
        length = np.linalg.norm(pts[v]-pts[w],axis=1)
        ratio = np.linalg.norm(q[:,:,v,:].astype(float)-q[:,:,w,:],axis=-1)/length
        near(ratio.max(-1),d['peak'][i],atol=1.e-10)
        for lane in (0,4,8,9):
            surface = q[lane,-1][faces].astype(float)
            assert np.isfinite(grids['right_calf'].gaps(surface)).sum()==d['covered'][i,lane,-1]
            if lane in (8,9):
                for j,key in enumerate(PROTECT):
                    lost = states[key+'_covered'][0]&~np.isfinite(grids[key].gaps(surface))
                    assert lost.sum()==d['lost'][i,lane,-1,j]
    if raw:
        q = np.load(raw/'predicted_q.npy',mmap_mode='r')
        equal(q[piece['rows']],piece['full'])
        equal(np.take(q[:,8],IDS,axis=2),piece['forecast'])


def policy_checks(p,model,grids,raw):
    piece = load(p/'observations.npz')
    a,report = student(p,piece['points'],model)
    if raw:
        with np.load(raw/'frames.npz') as frames:
            equal(frames['q'][(a['tick']-1440)//5][:,IDS],piece['points'])
    if (p/'decisions.npz').exists():
        dec = load(p/'decisions.npz')
        contract = read(p/'planner.json')
        update = rollout_inputs(dec,a,piece['forecast'],Policy(model))
        report.update(update)
        report['examples'] = piece['rows'].tolist()
        assert update['future_inputs']==update['updated_shape']
        assert verify_mppi(dec,contract,load(p/'motion.npz'),p)==len(a['tick'])
        example_scores(p,dec,piece,grids,raw)
    for k,v in read(p/'network_check.json').items():
        if k!='max_forward_m':
            assert report[k]==v,(p,k)
    return report


def pretest(review,lock,rawhash,model,grids,raw):
    p = review/'pretest'
    z = read(p/'verification.json')
    assert z['passed_zero'] and z['model']==lock['selected'] and z['code']==lock['code']
    assert z['utc']<=lock['utc']
    assert rawhash[lock['test']]==sha(p/'verification.json')
    parent = lock['test'].rsplit('/',1)[0]
    for group in ('B','Z','C'):
        assert rawhash[parent+'/'+group+'/raw.npz']==z['comparisons'][group]['hash']
    for name in ('raw','motion','frames','network','steps','coverage','intersections','settling0','windows','masks'):
        assert rawhash[f'{parent}/B/{name}.npz']==rawhash[f'{parent}/Z/{name}.npz']
    assert sha(p/'B/network.npz')==sha(p/'Z/network.npz')==rawhash[parent+'/B/network.npz']
    b = load(p/'B/network.npz')
    d = load(p/'zero.npz')
    equal(d['tick'],b['tick'])
    equal(d['issued'],b['action'])
    equal(b['action'],b['issued'])
    equal(d['ref_action'][:,0],b['action'])
    assert not d['noise'].any() and not d['fatal'].any()
    assert z['comparisons']['Z']['check']['updated_shape']>0
    proof = policy_checks(p/'C',model,grids,None if not raw else raw/parent/'C')
    assert proof['examples'] and proof['full_five']
    print('ZERO',len(b['tick']),'live controls identical. UNROLLED',proof['future_inputs'],'future inputs')


def member(path,lock,initials,rawhash,raw,model,grids):
    mode,case = path.name,path.parent.name
    prefix = 'formal/'+case+'/'+mode+'/'
    cond = read(path/'condition.json')
    assert cond['scene']==spec(case) and cond['group']==mode
    assert cond['model_sha256']==(None if mode=='A' else lock['selected']['sha256'])
    assert cond['source']==lock['code']['run7.py']
    for file in path.iterdir():
        if (prefix+file.name) in rawhash and file.name!='local.npz':
            assert rawhash[prefix+file.name]==sha(file),file
    assert read(path/'record.json')['source']==rawhash[prefix+'raw.npz']
    motion,mesh,con,m,cov = [load(path/(k+'.npz')) for k in ('motion','mesh','contacts','masks','coverage')]
    st,events,scores,res = [read(path/(k+'.json')) for k in ('states','events','scores','result')]
    assert len([e for e in events if e['event']=='reset'])==1
    raw_dir = raw/'formal'/case/mode if raw else None
    d = None
    if raw:
        with np.load(raw_dir/'raw.npz') as z:
            d = dict(q=z['q'],v=z['v'],folder=raw_dir)
            equal(d['q'][con['tick']-1440],con['q'])
            equal(d['q'][m['tick']-1440],m['q'])
            for key,v in motion.items():
                equal(z[key],v)
        equal(d['v'][0],con['v0'])
    equal(m['q'][0],initials[case][0])
    equal(con['v0'],initials[case][1])
    init = read(path/'initial.json')
    assert init==read(path.parent/'pair.json')['initial']
    assert digest(*(m[k][0] for k in sorted(m) if k.endswith('_covered')))==init['masks']
    assert digest(mesh['rest'])==init['rest'] and digest(mesh['faces'])==init['topology']
    assert digest(motion['j'][0],motion['tip'][0],motion['gap'][0])==init['pose']
    m5.windows(path,st,motion,d)
    m5.projections(m,scores,st,grids,mesh['faces'],cov)
    binds,releases = m5.bindings(motion,events,dict(zip(con['tick'],con['q'])),mesh,st)
    assert binds==res['closed'] and releases==res['released']
    m6.check_capture(path,read(path/'capture.json'),motion,raw/'formal' if raw else None)
    safe = m5.dynamics(path,motion)
    row = outcomes(path)
    assert safe==bool(not row['collision'])
    m6.local(path,row,mesh,events,d,motion)
    if 'S2' not in st:
        assert not row['passed'] and row['recovered'] is None and 'S2' not in row
    for j,ev in enumerate(e for e in events if e['event']=='release'):
        assert row[f'S{j+1}_at_release']==cov['count'][ev['tick']-1440]/9400.
    if (path/'network.npz').is_file():
        assert mode!='A'
        policy_checks(path,model,grids,raw_dir)
    else:
        assert mode=='A' or row['decisions']==0
    if (path/'decisions.npz').is_file():
        assert mode=='C'
    trace = read(path/'timing.json')
    assert len(trace)==row['decisions']
    print('ROLLOUT',case,mode,'OK' if row['passed'] else row['first_failure'],len(trace),'controls')
    return row,trace


def verify(review,raw=None,integrity=True):
    models = review.parent/'models'
    if integrity:
        hash_table = read(review/'sha256.json')
        for k,h in hash_table.items():
            assert sha(review.parent/k)==h,k
        print('REVIEW',len(hash_table),'files')
    lock,index = background(review,raw)
    initials = initial(review,lock)
    from grip_audit7 import audit as grip_audit
    grip_audit(review,index)
    projection(review)
    model = training(review,models,lock,index)
    from diagnose7 import measurements
    for key,records in zip(('domain_errors','cloth_sensitivity'),measurements(review),strict=True):
        saved = csvread(review/'development'/(key+'.csv'))
        assert len(saved)==len(records)
        for row,expected in zip(saved,records,strict=True):
            for k,v in expected.items():
                if isinstance(v,(float,np.floating)):
                    near(float(row[k]),v,rtol=5.e-5,atol=2.e-5)
                else:
                    assert row[k]==str(v)
    xyz = load(review/'regions.npz')
    grids = {k:m5.RayGrid(xyz[k+'_xyz']) for k in m5.PARTS}
    pretest(review,lock,index,model,grids,raw)
    formal = review/'formal'
    runs = read(formal/'runs.json')
    assert [(r['condition']['scene']['id'],r['condition']['group']) for r in runs]==[
        (case,g) for case in lock['keys'] for g in 'ABC']
    assert lock['utc']<=runs[0]['start'] and all(a['end']<=b['start'] for a,b in zip(runs,runs[1:]))
    values = read(review/'report.json')
    rows = csvread(review/'results.csv')
    assert len(rows)==len(runs)==18
    total = {k:[] for k in 'ABC'}
    stamps = {k:[] for k in 'ABC'}
    decisions = []
    pairs = []
    for case in lock['keys']:
        base = formal/case
        pair = read(base/'pair.json')
        assert pair['lock']==sha(review/'freeze.json')
        trio = []
        for mode in 'ABC':
            path = base/mode
            r,trace = member(path,lock,initials,index,raw,model,grids)
            dest, = [v for v in rows if v['case']==case and v['group']==mode]
            for k,val in r.items():
                if isinstance(val,(float,np.floating)):
                    near(float(dest[k]),val,rtol=1.e-7,atol=1.e-9)
                else:
                    assert dest[k]==('' if val is None else str(val)),(dest[k],val)
            if not r['recovered'] and 'S2' not in r:
                assert not dest.get('S2')
            total[mode].append(dict(r,comparable=pair['comparable']))
            stamps[mode].extend(trace)
            trio.append(r)
            if (path/'decisions.npz').is_file():
                d = load(path/'decisions.npz')
                similar(mppi(d),values['cases'][case])
                decisions.append(d)
        assert pair['comparable']==all(v['initialized'] for v in trio)
        pairs.append(pair['comparable'])
    assert values['paired']==sum(pairs) and values['attempted']==6
    for k in 'ABC':
        similar(values['all'][k],counts(total[k]))
        similar(values['matched'][k],counts([r for r in total[k] if r['comparable']]))
        similar(values['time'][k],times(stamps[k]))
    if decisions:
        whole = {k:np.concatenate([d[k] for d in decisions]) for k in
            ('fatal','issued','ref_action','cost','reason','error','unbind','ref_active')}
        similar(values['planning'],mppi(whole))
    from forecast7 import audit as audit_forecast
    audit_forecast(review,raw)
    from stretch7 import audit as audit_release
    audit_release(review)
    if integrity or (review/'closeups/index.csv').is_file():
        from sections7 import verify as verify_sections
        verify_sections(review)
    media = review/'media'
    if media.exists():
        for case in lock['keys']:
            metadata = read(media/(case+'.json'))
            assert metadata['sha256']==sha(media/(case+'.mp4'))
            assert metadata['sources']==[index[f'formal/{case}/{g}/frames.npz'] for g in 'ABC']
            assert len(metadata['ticks'])==int(metadata['nb_frames'])
            if not metadata['hold_only']:
                equal(metadata['ticks'],np.arange(1440,max(metadata['stop'])+1,5))
        if any(not r['passed'] for y in total.values() for r in y):
            reel = read(media/'failures.json')
            assert sha(media/'failures.mp4')==reel['sha256']
            where = 0
            for clip in reel['clips']:
                assert clip['frame']==where and clip['end_frame']+1==where+len(clip['ticks'])
                assert clip['ticks'][clip['impact_frame']-where]==clip['tick']
                assert clip['ticks'][-clip['hold']:]==[clip['ticks'][-1]]*clip['hold']
                assert clip['hash']==index[clip['src']+'/raw.npz']
                for g in clip['groups']:
                    assert clip['hash']==index['formal/'+clip['case']+'/'+g+'/raw.npz']
                where = clip['end_frame']+1
            assert where==int(reel['nb_frames'])
            for k in 'ABC':
                for x in total[k]:
                    if x['passed']:
                        continue
                    clips = [v for v in reel['clips'] if k in v['groups'] and v['case']==x['case']]
                    assert any(x['first_tick']==v['tick'] and v['tick'] in v['ticks'] for v in clips)
                    for flag,code in [('ik_failure','ik'),('empty2','empty2'),('no_regrasp','no_regrasp')]:
                        if x[flag]:
                            assert any(v['code']==code and v['tick']==x['last'] for v in clips)
    from verify_rgbd7 import verify as verify_sensors
    if integrity or (review/'cameras/summary.json').is_file():
        verify_sensors(review)
    print('VERIFIED',values['paired'],'paired',*[k+'='+str(values['all'][k]['passed']) for k in 'ABC'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--evidence',type=Path,default=HERE/'evidence')
    p.add_argument('--raw',type=Path)
    p.add_argument('--building',action='store_true',help='Before publishing the review manifest')
    args = p.parse_args()
    verify(args.evidence,args.raw,not args.building)
