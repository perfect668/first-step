"""Offline re-scoring using portable witnesses. Optional server-side byte inventory."""
from pathlib import Path
from collections import defaultdict,Counter
from hashlib import sha256
import argparse,io,sys,json,zipfile,os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from summary9 import HERE,readrows,summary,TESTS,GROUPS
sys.path.insert(0,str(HERE.parent/'m7'))
from features7 import IDS,Policy,observe
from common7 import PROTECT,read,sha

def close(a,b,tol=1.e-8):
    a,b=float(a),float(b)
    assert np.isfinite(a) and np.isfinite(b) and abs(a-b)<=tol+abs(b)*1.e-7,(a,b,tol)

def records(p):
    d=defaultdict(list)
    for r in readrows(p):d[r['test']+'/'+r['key']+'/'+r['group']].append(r)
    return d

def verify_frozen(f,archive):
    assert read(HERE/'protocol9.json')==f['parameters']
    assert f['seeds']==[r for r in read(HERE.parent/'m7/split.json')['scenes'] if r['split']=='reserve_M9']
    assert [s['id'] for s in f['seeds']]==[f'm9_{i:02d}' for i in range(20)]
    for root,field in [(HERE.parent,'source'),(HERE,'development_source')]:
        for k,v in f[field].items():
            p=root/k
            if sha(p)!=v:
                assert p.suffix in ('.json','.sh','.py','.cc','.txt','.cpp','.md')
                assert sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==v,p
    assert {k:v['sha256'] for k,v in archive['inputs'].items()}==f['models']
    return len(f['source'])

def binding(c):
    ids=c['ids']
    if not ids:return False
    assert all(0<=j<1891 for j in ids)
    samples=np.asarray(c['samples_m'],float)
    assert samples.shape==(len(ids),3)
    assert (np.abs(samples)<=[.009,.002,.012]).all() and (samples[:,2]<=0).all()
    if c['method']=='linear_edge':
        w=np.asarray(c['weights'])
        assert len(ids)==2 and (w>=0).all() and (w<=1).all() and np.linalg.matrix_rank(w)==2
        assert np.allclose(w@np.asarray(c['local_m']),samples,rtol=0,atol=1.e-12)
    else:assert c['method']=='vertex' and len(ids)==1
    return True

def rescore(e,w,b,limit):
    states=list(w['states'])
    assert states==list(b['names'])==['S0','S1','S2'][:len(states)]
    assert b['right_calf_n']==9400
    masks={k:np.unpackbits(b[k],axis=1,count=int(b[k+'_n'])).astype(bool)
           for k in ('right_calf','face',*PROTECT)}
    stable=[];covered=[];face=[];exposure=[]
    for i,k in enumerate(['S0','S1','S2']):
        if k not in states:
            assert not any(v for key,v in e.items() if key.startswith(k+'_'))
            continue
        t=int(b['tick'][i]);s=w['states'][k]
        assert t==s['tick']==int(e[k+'_tick'])
        assert (i==0 and t==1440) or (i>0 and s['wait_ticks']==1440)
        x='window_'+k+'_'
        assert np.array_equal(b[x+'tick'],np.arange(t-60,t+1))
        a=b[x+'extent']
        vals=dict(rms_mm_s=np.sqrt(b[x+'v2'].mean()),max_mm_s=b[x+'vmax'].max(),
                rms_extent_mm=np.sqrt(np.mean(a**2)),max_extent_mm=a.max())
        for j,val in vals.items():close(val,s['window'][j],5e-5)
        valid=all(vals[j]<=limit[j] for j in ('rms_mm_s','rms_extent_mm','max_extent_mm'))
        assert valid==s['stable']==bool(int(e[k+'_stable']))
        stable.append(valid)
        x=masks['right_calf'][i]
        assert x.sum()==s['target']['covered']
        frac=x.mean()
        close(e[k+'_pct'],100*frac)
        passed=frac<=.2 if i==1 else frac>=.90
        assert int(e[k+'_target'])==passed
        covered.append(passed)
        face.append(int(masks['face'][i].sum()))
        assert face[-1]==int(e[k+'_face'])
        good=True
        for j in PROTECT:
            init=masks[j][0];cur=masks[j][i]
            val=e[k+'_'+j+'_pct']
            if not init.any():assert val==''
            else:
                loss=(init&~cur).sum()/init.sum()
                close(val,loss*100)
                if loss>.10:
                    exposure.append(k+' '+j+' exposure')
                    good=False
        assert int(e[k+'_safe'])==int(passed and valid and not face[-1] and good)
    c=w['closes'];est=w['estimated_closes'];r=w['releases']
    assert len(c)==len(est)<=2 and len(w['freed'])==len(r)==int(e['releases'])<=len(c)
    assert [a['ids'] for a in c]==w['verdict']['closed']
    assert e['rescan']==(str(int(w['scans'][0]['selected'])) if w['scans'] else '')
    for j,key in enumerate(('first','second')):
        if j<len(c):
            assert c[j]['tick']==est[j]['tick']
            assert int(e[key])==binding(c[j]) and int(e['est_'+key])==binding(est[j])
        else:assert e[key]==e['est_'+key]==''
    for a,d,h in zip(c,r,w['freed']):
        assert a['ids']==d['ids']==h['ids'] and a['local_m']==d['local_m']
        assert a['tick']<d['tick']==h['tick']==d['first_open_tick']-1
    audit=w['audit']
    assert audit['first']==1440 and audit['last']==int(e['last_tick'])==w['verdict']['last']
    assert min(audit['margin_rad'])>=0 and audit['ratio_max']<=1+1.e-9
    assert max(audit['command_xyz_m'],audit['command_angle_rad'])<1.e-7
    assert audit['max_full_fk_mismatch']<1.e-9 and audit['tracked_pin_error_m']<=2.e-6
    assert len(w['hits'])==int(e['hit_pairs'])
    reasons=[a['reason'] for a in w['stopped']]
    if w['hits']:reasons.append('robot surface intersection')
    penetrates=any(u['inside_frames'] for u in w['support'].values())
    assert penetrates==int(e['penetration'])
    if penetrates:reasons.append('cloth mid-surface penetration')
    if not all(stable):reasons.append('settling timeout')
    if any(face):reasons.append('head/face covered')
    if not covered[0]:reasons.append('S0 coverage')
    if len(c)!=2 or not all(a['ids'] for a in c) or len(r)!=2:
        reasons.append('two effective pinches and releases required')
    if len(covered)<2 or not covered[1]:reasons.append('S1 not reached or coverage high')
    if len(covered)<3 or not covered[2]:reasons.append('S2 not reached or coverage low')
    reasons.extend(exposure)
    assert reasons==w['verdict']['reasons'],(reasons,w['verdict'])
    assert e['failure']==' | '.join(' '.join(a.split()) for a in reasons)
    assert (not reasons)==w['verdict']['passed']==bool(int(e['passed']))

def triggers(e,rows):
    assert len(rows)==int(e['distinct_checks'])
    first=[None,None];prev=0
    for a in rows:
        t=int(a['tick']);x=float(a['tip_x'])>.690
        assert t>prev and int(a['position'])==x
        prev=t
        for j,(p,q) in enumerate([('estimate_pct','trigger'),('truth_pct','truth_trigger')]):
            flag=x and float(a[p])>=98.7
            if flag and first[j] is None:first[j]=t
            assert int(a[q])==flag
    for v,k in zip(first,['trigger_tick','truth_trigger_tick']):assert e[k]==str(v or '')
    if e['release_tick']:
        assert int(e['releases'])==2 and int(e['release_tick'])==(first[0] or prev)
        assert e['release_mode']==('threshold' if first[0] else 'phase_end')

def review_action(e,w,rows,sensors,x,policy,cfg):
    n=len(rows);m=e['group'] in 'BD'
    sensor={int(s['tick']):s for s in sensors}
    assert int(e['observations'])==len(sensor)==len(sensors)
    assert n==int(e['network']) and int(e['mppi'])==n*m
    for t,s in sensor.items():
        assert t%5==0 and 1440<=t<=int(e['last_tick'])
        if e['group'] in 'AB':
            assert not s['rgb'] and not s['crop'] and float(s['used_mm'])==0
        else:assert len(s['rgb'])==len(s['crop'])==64 and float(s['vision_ms'])>0
    for k in ('issued','corrected','fallback','fatal','solver_fails','mppi_usable'):
        assert int(e[k])==sum(int(a[k]) for a in rows)
    if not n:
        assert x is None
        return 0.
    assert x['obs'].shape==(n,232)
    assert ('plan_input_hash' in x)==m
    assert np.array_equal(x['tick'],[int(a['tick']) for a in rows])
    assert (np.diff(x['tick'])>0).all() and x['tick'][0]==int(e['through_tick'])
    pred=policy(x['obs'])
    error=float(np.abs(pred-x['action']).max())
    assert error<1.e-6,error
    if m:
        rng=np.random.default_rng(w['s0_pose']['seed'])
        assert x['plan_cost'].shape==(n,10) and x['plan_applied'].shape==(n,10,5,3)
        assert x['plan_weights'].shape==(n,8)
    for i,a in enumerate(rows):
        t=int(a['tick'])
        assert t in sensor and a['phase']==x['phase'][i] and int(a['cursor'])==x['cursor'][i]
        assert bool(int(sensor[t]['true_pins']))==bool(int(a['held']))
        v=x['obs'][i];tip=np.eye(4)
        tip[:3,3]=v[192:195];tip[:3,:2]=v[195:201].reshape(3,2)
        q=np.zeros((1891,3))
        q[IDS]=v[:192].reshape(64,3)
        assert np.array_equal(v,observe(q,tip,v[201],a['phase'],int(a['cursor']),x['anchor'][i]))
        y=x['issued'][i];u=x['action'][i]
        ok=bool(int(a['issued']))
        assert ok==np.isfinite(y).all()
        for k,d in zip('xyz',u):close(a['prior_'+k+'_mm'],1000*d)
        dy=u
        if m:
            assert a['snapshot']==x['plan_input_hash'][i]
            assert np.array_equal(x['plan_ref_action'][i,0],u)
            z=rng.normal(0,cfg['sigma_m'],(4,5,3))
            assert np.allclose(x['plan_noise'][i,:8],np.concatenate((z,-z)),rtol=0,atol=1.e-14)
            cost=x['plan_cost'][i,:8];good=np.isfinite(cost);wt=np.zeros(8)
            assert int(a['valid'])==int((x['plan_error'][i,:8]==0).sum())
            if good.any():
                s=cost[good]
                prob=np.exp((s.min()-s)/cfg['temperature'])
                wt[good]=prob/prob.sum()
                cause='no_contrast' if np.ptp(s)<=cfg['tie'] else ''
            else:cause='no_valid'
            mix=np.einsum('k,kht->ht',wt,x['plan_applied'][i,:8]) if good.any() else np.zeros((5,3))
            assert np.allclose(wt,x['plan_weights'][i],atol=1.e-12,rtol=0)
            assert np.allclose(mix,x['plan_weighted'][i],atol=1.e-12,rtol=0)
            reason=str(x['plan_reason'][i])
            assert reason==a['reason'] and (cause==reason or reason=='short_reference' or reason.startswith('mix_'))
            assert int(a['fallback'])==int(ok and bool(reason))
            assert int(a['fatal'])==int(x['plan_fatal'][i]) and (not int(a['fatal']) or not ok)
            assert int(a['solver_fails'])==int((x['plan_solver_error'][i]!=0).sum())
            if not reason:dy=u+mix[0]
            if ok:
                which=8 if reason else 9
                assert x['plan_ok'][i,which,0]
                close(a['predicted_pct'],x['plan_covered'][i,which,0]/94.)
                assert float(a['next_mm'])>=0
        if ok:
            assert np.allclose(y,dy,rtol=0,atol=1.e-12)
            change=np.linalg.norm(y-u)*1000
            close(a['correction_mm'],change)
            assert int(a['corrected'])==int(change>1.e-9)
            actual=[]
            for k,d in zip('xyz',y):
                close(a['issue_'+k+'_mm'],1000*d)
                actual.append(float(a['actual_'+k+'_mm']))
            assert np.linalg.norm(np.asarray(actual)-y*1000)<1.e-4
        else:
            assert t==int(e['last_tick']) and i==n-1
    return error

def timeline_check(e,w,rows,sensors,controls,triggers):
    ticks={int(r['tick']):r for r in rows}
    assert len(ticks)==len(rows) and list(ticks)==list(range(1440,int(e['last_tick'])+1,5))
    angles={int(v['tick']):v for v in sensors}
    assert set(angles)=={t for t,r in ticks.items() if r['raw_count']!='' or r['used_count']!=''}
    for t,r in ticks.items():
        assert 0<=int(r['truth_count'])<=9400
        if t in angles:
            assert 0<=int(r['raw_count'])<=9400 and 0<=int(r['used_count'])<=9400
            if e['group'] in 'AB':assert r['raw_count']==r['used_count']==r['truth_count']
            assert r['actual_pins']==angles[t]['true_pins']
        for label,field in [('closes','actual_pins'),('estimated_closes','belief_pins')]:
            pins=0
            for j,c in enumerate(w[label]):
                if c['tick']<=t and (j>=len(w['releases']) or t<=w['releases'][j]['tick']):pins=len(c['ids'])
            assert pins==int(r[field])
    for v in w['states'].values():assert int(ticks[v['tick']]['truth_count'])==v['target']['covered']
    for a in controls:
        t=int(a['tick'])
        if int(a['issued']):
            assert ticks[t+5]['phase']==a['phase']
            if a.get('next_pct'):close(a['next_pct'],int(ticks[t+5]['truth_count'])/94)
    for a in triggers:
        v=ticks[int(a['tick'])]
        close(a['truth_pct'],int(v['truth_count'])/94.)
        close(a['estimate_pct'],int(v['used_count'])/94.)
        close(a['tip_x'],float(v['tip_x_mm'])/1000.)
    return len(rows)

def review_push(e0,e1,a,b,r,archive,spec,cmd0,cmd1):
    assert e0['initial']==e1['initial']
    assert not a['push']['enabled'] and b['push']['enabled'] and spec==b['push']['spec']
    assert int(r['change'])==int(e1['passed'])-int(e0['passed'])
    assert int(r['applied'])==int(e1['pushed'])==b['push']['initiated']
    trace=b['push']['trace']
    n=len(trace)
    assert n==int(r['pushed_ticks'])==int(e1['push_ticks'])
    if not n:
        assert not int(r['applied']) and r['same_trajectory']=='1'
        assert a['raw_sha']==b['raw_sha'] and r['change']=='0'
        return
    assert int(e1['first'])==1 and not set(spec['ids']).intersection(b['closes'][0]['ids'])
    orig=int(r['origin_tick'])
    assert orig==int(e1['through_tick'])+5*spec['after_controls']
    assert [u['tick'] for u in trace]==list(range(orig+1,orig+n+1))
    assert int(r['finished'])==int(n==spec['duration_ticks'])
    assert len(r['pre_sha'])==64
    f='impact/'+r['key']+'_'+r['group']+'.npz'
    with np.load(io.BytesIO(archive.read(f)),allow_pickle=False) as z:
        p=z['patch'];t=z['tick'];stroke=z['stroke'];load=z['load']
        assert np.array_equal(t,np.arange(orig,min(int(e0['last_tick']),int(e1['last_tick']))+1))
        assert np.array_equal(load,np.array([u['load_N'] for u in trace]))
        assert np.allclose(stroke,.5*spec['travel_m']*(1-np.cos(np.pi*np.arange(1,n+1)/spec['duration_ticks'])))
        assert load.min()>=0 and load.max()<=spec['stiffness_N_per_m']*spec['travel_m']+1.e-8
        before=np.array([u['before'] for u in trace])
        actual=np.clip(stroke[:,None]-before,0.,spec['travel_m'])*spec['stiffness_N_per_m']
        assert np.allclose(load,actual,rtol=0,atol=1.e-10)
        assert p[0]==0 and z['tip'][0]==0 and z['mean'][0]==0
        mask=p>10.
        d=np.diff(np.r_[False,mask,False].astype(int))
        lengths=np.flatnonzero(d<0)-np.flatnonzero(d>0)
        assert int(r['above_at_cut'])==mask[-1]
        for k,v in dict(integrated_hem_mm_s=p[1:].sum(dtype=np.float64)/120.,fraction_gt10=mask[1:].mean(),
                held_gt10_s=mask.sum()/120,longest_gt10_s=lengths.max(initial=0)/120,
                mean_mesh_mm=z['mean'][1:].mean(),peak_hem_mm=p.max(),hem_error_at_end_mm=p[n],
                peak_hand_mm=z['tip'].max(),hem_extra_z_mm=z['axial'][n],impulse_Ns=load.sum()/120,
                mae_calf_pp=np.abs(z['disturb_pct']-z['normal_pct']).mean()).items():close(r[k],v,1.e-5)
    old={(u['tick'],u['phase'],u['cursor']):u for u in cmd0 if int(u['tick'])>=orig}
    vals=[]
    for u in cmd1:
        v=old.get((u['tick'],u['phase'],u['cursor']))
        if v and u.get('next_mm') and v.get('next_mm'):vals.append(float(u['next_mm'])-float(v['next_mm']))
    assert int(r['n_paired_predictions'])==len(vals)
    if vals:close(r['extra_pred_mm'],np.mean(vals))

def verify(folder,partial,server):
    cfg=read(folder/'freeze.json')
    seal=sha(folder/'freeze.json')
    ar=read(folder/'archive.json')
    deps=verify_frozen(cfg,ar)
    if (folder/'development').is_dir():
        for rel,h in cfg['old_checks']['diagnostics'].items():
            path=Path(rel)
            filename=path.parent.name+'.json' if path.parent.parent.name=='probes' else path.name
            assert sha(folder/'development'/filename)==h,rel
    manifest=folder/'server_files.csv.gz'
    assert sha(manifest)==ar['server_files_sha']
    files={r['path']:r for r in readrows(manifest)}
    assert len(files)==ar['entries']
    assert files['freeze.json']['sha256']==seal
    if server:
        root=Path(ar['root']).resolve()
        checked=0
        for i,(rel,row) in enumerate(files.items()):
            path=(root/rel).resolve()
            assert path.is_relative_to(root) and path.stat().st_size==int(row['bytes']) and sha(path)==row['sha256'],rel
            checked+=path.stat().st_size
            if i%1000==999:print('BYTES',i+1,checked,flush=True)
        for row in ar['inputs'].values():
            assert sha(Path(row['path']))==row['sha256']
        for path,h in ar.get('libraries',{}).items():assert sha(Path(path))==h==cfg['libraries'][Path(path).name]
        print('VERIFIED ARCHIVE',len(files),checked,'bytes',flush=True)
    print('Frozen',seal,'sources',deps,flush=True)
    result,pairs=summary(folder,partial)
    assert result==read(folder/'summary.json')
    tables=readrows(folder/'pairs.csv')
    assert len(pairs)==len(tables)
    for a,b in zip(pairs,tables):assert {k:str(v) for k,v in a.items() if str(v)}=={k:v for k,v in b.items() if v}
    settings=read(HERE.parent/'m4/config.json')['settling']
    policy=Policy(HERE.parent/'m7/models/online.npz')
    assert policy.sha==cfg['models']['policy']
    episodes=records(folder/'episodes.csv')
    shots=records(folder/'observations.csv.gz')
    actions=records(folder/'actions.csv.gz')
    checks=records(folder/'spread_checks.csv')
    cameras=records(folder/'capture.csv')
    grasps=records(folder/'grips.csv')
    timeline=records(folder/'timeline.csv.gz')
    assert set(timeline)==set(episodes)
    bank={}
    from gates9 import gates
    gates(folder)
    from alignment9 import run as compare_grips
    compare_grips(folder,partial)
    received=[]
    err=totalcmd=totalimg=totalframes=0
    if not partial:assert set(cameras)==set(episodes) and len(episodes)==160
    with zipfile.ZipFile(folder/'witness.zip') as z:
        assert len(set(z.namelist()))==len(z.namelist())
        for key,rows in episodes.items():
            assert len(rows)==1
            e=rows[0]
            try:
                t,k,g=key.split('/')
                get=lambda name:z.read(key+'/'+name)
                meta=get('complete.json')
                assert e['receipt']==sha256(meta).hexdigest()==files[key+'/complete.json']['sha256']
                c=json.loads(meta)
                w=json.loads(get('witness.json'))
                assert w['verdict']==c['result']
                assert int(e['completed'])==1 and c['seal']==w['times']['seal']==seal
                assert w['times']['start']>=cfg['created_epoch']
                assert w['s0_pose']==cfg['seeds'][int(k[-2:])] and k==w['s0_pose']['id']
                for f,h in c['files'].items():assert files[key+'/'+f]['sha256']==h
                assert c['files']['initial.json']==e['initial'] and c['files']['motion.npz']==w['motion_sha']
                for field in ('wall_s','post_s'):close(c[field],e[field])
                close(e['unscored_s'],c['execution_s'])
                close(e['wall_s'],float(e['unscored_s'])+float(e['post_s']),1.e-4)
                close(e['sim_s'],(int(e['last_tick'])-1440)/120)
                bank[key]=w
                received.append((w['times']['start'],w['times']['end'],key))
                with np.load(io.BytesIO(get('states.npz')),allow_pickle=False) as b:rescore(e,w,b,settings)
                triggers(e,checks[key])
                timeline_check(e,w,timeline[key],shots[key],actions[key],checks[key])
                for a in grasps[key]:
                    j=('first','second')[int(a['grasp'])-1]
                    assert a.get('actual','')==e[j] and a.get('estimated','')==e['est_'+j]
                x=None
                if actions[key]:
                    with np.load(io.BytesIO(get('inputs.npz')),allow_pickle=False) as h:x={j:h[j] for j in h}
                err=max(err,review_action(e,w,actions[key],shots[key],x,policy,cfg['mppi']))
                totalcmd+=len(actions[key])
                totalimg+=len(shots[key]) if g in 'CD' else 0
                if key in cameras:
                    assert len(cameras[key])==1
                    v=cameras[key][0]
                    assert v['frames_sha']==c['files']['frames.npz']
                    assert v['receipt']==files['cameras/'+key+'/capture.json']['sha256']
                    assert int(v['last'])==int(e['last_tick'])==1440+5*(int(v['n'])-1)
                    assert int(v['live_matched'])==(len(shots[key]) if g in 'CD' else 0)
                    assert len(v['blocks'].split())==(int(v['n'])+95)//96
                    for block in v['blocks'].split():assert 'cameras/blocks/'+block+'/proof.json' in files
                    totalframes+=int(v['n'])
            except Exception:
                print('Check episode',key,file=sys.stderr)
                raise
        registered=sorted(received)
        assert all(a[1]<=b[0] for a,b in zip(registered,registered[1:]))
        if not partial:
            assert [v[2] for v in registered]==[t+'/'+s['id']+'/'+g for t in TESTS for s in cfg['seeds'] for g in 'CDAB']
        impacts=readrows(folder/'impact.csv') if (folder/'impact.csv').exists() else []
        assert len(set((a['key'],a['group']) for a in impacts))==len(impacts)
        for r in impacts:
            x,y=[t+'/'+r['key']+'/'+r['group'] for t in TESTS]
            review_push(episodes[x][0],episodes[y][0],bank[x],bank[y],r,z,cfg['parameters']['perturb'],actions[x],actions[y])
    if (folder/'contact/contact.json').is_file():
        from contact9 import validate
        proof=validate(folder/'contact')
        rel=proof['case']
        assert rel=='normal/m9_10/B' and proof['receipt']==episodes[rel][0]['receipt']
        for k,n in [('source','intersections.npz'),('q','q120.zst'),('motion','motion.npz')]:
            assert proof[k]==files[rel+'/'+n]['sha256']
        assert [s['record']['tick'] for s in proof['samples']]==[*range(5382,5391),5951,5952]
    samples=folder/'samples'
    if (samples/'receipt.json').is_file():
        source='normal/m9_00/C'
        values={int(r['tick']):r for r in shots[source]}
        for row in read(samples/'receipt.json'):
            t=row['tick']
            sample=samples/str(t)
            assert row['source']==episodes[source][0]['receipt']
            assert row['block'] in cameras[source][0]['blocks'].split()
            assert row['streams']['kinect_top_rgb']['pixel_hash']==values[t]['rgb']
            assert row['streams']['input392']['pixel_hash']==values[t]['crop']
            for name,receipt in row['streams'].items():
                assert sha(sample/(name+'.png'))==receipt['file_hash']
            assert sha(sample/'sensors.jpg')==row['board']
            assert sha(sample/'surface.npz')==row['geometry']
            with np.load(sample/'surface.npz',allow_pickle=False) as h:
                assert h['tick']==t and h['faces'].shape==(3600,3)
                assert h['raw'].shape==h['actual'].shape==h['used'].shape==(1891,3)
                assert np.array_equal(h['ids'],IDS)
                for q,k in [('raw','raw_mm'),('used','used_mm')]:
                    close(values[t][k],(np.linalg.norm(h[q]-h['actual'],axis=1)*1000.).mean(),1.e-4)
                if 'observation' in h:
                    assert np.array_equal(h['used'][IDS].ravel(),h['observation'][:192])
                    assert np.allclose(policy(h['observation']),h['prior'],atol=1.e-6,rtol=0)
                    assert np.array_equal(h['issued'],h['prior'])
    for path in (folder/'media').glob('*.mp4'):
        item=read(path.with_suffix('.json'))
        meta=item['video']
        assert meta['sha256']==sha(path)
        if 'end_ticks' in item:
            assert int(meta['nb_frames'])==1+(item['last']-item['first'])//item['stride']
            for g,src in zip(GROUPS,item['source']):
                assert src==files[item['condition']+'/'+item['case']+'/'+g+'/frames.npz']['sha256']
        elif item.get('paired_push'):
            assert len(item['source'])==2
            a,b=[t+'/'+item['case']+'/'+item['group'] for t in TESTS]
            for name,source in zip((a,b),item['source']):
                assert set(source)=={'q120.zst','motion.npz','push.json','complete.json'}
                for k,v in source.items():assert files[name+'/'+k]['sha256']==v
            n=int(meta['nb_frames'])
            assert n==item['last']-item['first']+1 and (item['step_hz'],item['display_hz'])==(120,24)
            push=bank[b]['push']
            assert item['sites']==push['spec']['ids'] and push['complete']
            loc=np.asarray(item['positions_m'])
            assert loc.shape==(2,n,len(item['sites']),3)
            delta=(loc[1]-loc[0])*1000
            offset=item['origin']-item['first']
            assert np.all(delta[:offset+1]==0.)
            avg=np.linalg.norm(delta,axis=2).mean(axis=1)
            height=delta[:,:,2].mean(axis=1)
            assert np.allclose(avg,item['mean_separation_mm'],atol=2.e-5)
            assert np.allclose(height,item['vertical_mm'],atol=2.e-5)
            for log in push['trace']:
                j=log['tick']-item['first']
                close(item['load_N'][j],sum(log['load_N']))
                close(item['surface_travel_mm'][j],log['stroke']*1000.)
            with zipfile.ZipFile(folder/'witness.zip') as data:
                rel='impact/'+item['case']+'_'+item['group']+'.npz'
                with np.load(io.BytesIO(data.read(rel)),allow_pickle=False) as seq:
                    cut=slice(0,n-offset)
                    assert np.array_equal(np.arange(item['origin'],item['last']+1),seq['tick'][cut])
                    assert np.allclose(seq['patch'][cut],avg[offset:],atol=2.e-5)
                    assert np.allclose(seq['axial'][cut],height[offset:],atol=2.e-5)
        elif 'matched_crop' in item:
            rel='/'.join((item['condition'],item['case'],item['group']))
            v={int(a['tick']):a for a in timeline[rel]}
            assert item['source']==episodes[rel][0]['receipt']
            assert item['matched_crop']==item['matched_rgb8']==len(actions[rel])==len(item['ticks'])
            assert item['matched_crop']*item['repeats']==int(meta['nb_frames'])
            assert item['ticks']==[int(a['tick']) for a in actions[rel]]
            for k,values in zip(('truth_count','used_count','raw_count'),item['coverage_pct']):
                for t,val in zip(item['ticks'],values):close(int(v[t][k])/94,val)
        elif 'reclose' in item:
            assert int(meta['nb_frames'])==item['last']-item['first']+1
            assert item['step_hz']==120 and item['display_hz']==24
            assert [s['g'] for s in item['jaw']]==['C','D']
            for s in item['jaw']:
                rel='normal/'+item['case']+'/'+s['g']
                for k,h in s['files'].items():assert h==files[rel+'/'+k]['sha256']
                r=grasps[rel][1]
                assert int(r['close_tick'])==item['reclose']
                assert [int(r['edge']),int(r['next'])]==s['ids']
                assert bank[rel]['closes'][1]['ids']==s['actual']
                assert bank[rel]['estimated_closes'][1]['ids']==s['claim']
                a,b=[np.asarray(s[k]) for k in ('real','used')]
                close(float(np.linalg.norm((a-b).mean(axis=0))),r['close_mid_mm'],1.e-5)
                for prefix,m in [('true',a),('est',b)]:
                    u,v=m
                    close(r[prefix+'_span_mm'],abs(v[0]-u[0]),1.e-5)
                    spans=int(min(u[0],v[0])<=-8 and max(u[0],v[0])>=8)
                    assert spans==int(r[prefix+'_spans'])
                    if spans:
                        for x,sign in ((-8,'minus'),(8,'plus')):
                            vals=u+(v-u)*(x-u[0])/(v[0]-u[0])
                            close(vals[1],r[prefix+'_depth_'+sign+'_mm'],1.e-5)
                            close(vals[2],r[prefix+'_y_'+sign+'_mm'],1.e-5)
        elif 'close' in item:
            assert int(meta['nb_frames'])==item['last']-item['first']+1
            assert item['source_hz']==120 and item['display_hz']==24
            for g,h,obs in zip(item['groups'],item['sources'],item['actual']):
                rel='normal/'+item['case']+'/'+g
                assert h==files[rel+'/q120.zst']['sha256']
                r=grasps[rel][0]
                assert int(r['close_tick'])==item['close']
                for sign,(depth,normal) in zip(('minus','plus'),obs):
                    close(depth,r['true_depth_'+sign+'_mm'])
                    close(normal,r['true_y_'+sign+'_mm'])
    print('PASSED','partial' if partial else 'full','episodes',len(episodes),'comparisons',len(pairs),
          'push pairs',len(impacts),'policy evaluations',totalcmd,'max |MLP error| (m)',float(err),
          'camera frames x4',totalframes,'online RGB',totalimg,flush=True)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Re-run without -O')
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('folder',nargs='?',type=Path,default=HERE/'evidence')
    args.add_argument('--partial',action='store_true',help='accept in-progress exports')
    args.add_argument('--server',action='store_true',help='also hash all large execution and camera files on the original host')
    a=args.parse_args()
    verify(a.folder,a.partial,a.server)
