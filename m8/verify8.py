"""Portable M8 verification. Requires only Python 3.10+ and NumPy.

The local archive holds the selected source contracts, raw M7 action model,
full per-call 232-D inputs, mask witnesses, and lossless 3-D keyframes.
With --archive also inspect all continuous estimates and original RGB/mesh files.
"""
import argparse, base64, csv, json, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
M=HERE.parent/'m7'
sys.path.insert(0,str(M))
from common7 import read,load,sha,digest,PROTECT,STAGES,REMOVE,RETURN
from features7 import IDS,Policy
from input8 import affine,project

BASELINE='7bae9a7163e25c9ba46f8d37c774695808adfa64'
POLICY='acb66825c628ae98d3915f74966e5abf0d8043a92e7abfcd750c91a4e8627e9f'
DINO='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
SPLITS={'train':(48,99,55681),'validation':(4,35,25634),'comparison':(6,18,10727)}
METHODS=('mean','shuffle','rgb')
ZONES=('right_calf',*PROTECT)
BLANK=(None,'')

def rows(path):
    with Path(path).open(encoding='utf-8',newline='') as h:return list(csv.DictReader(h))

def data_script(path,name):
    text=path.read_text(encoding='utf-8').strip()
    prefix='window.'+name+'='
    assert text.startswith(prefix) and text.endswith(';')
    return json.loads(text[len(prefix):-1])

def near(a,b,tol=1.e-6):
    np.testing.assert_allclose(np.asarray(a,float),np.asarray(b,float),rtol=5.e-7,atol=tol,equal_nan=True)

def equal(a,b):np.testing.assert_array_equal(a,b)
def norm(a):return np.linalg.norm(a,axis=-1)
def stat(a):
    a=np.array(a).reshape(-1)
    if not len(a):return {}
    return dict(mean=a.mean(dtype=float),median=np.median(a),p95=np.quantile(a,.95),max=a.max())

def summary(a,r,tol=.0001):
    assert int(r['n'])==len(a)
    for f,x in stat(a).items():near(r[f],x,tol)

def avg(a):return np.mean(a) if len(a) else None

def content_manifest(src):
    path=src/'sha256sums.txt'
    checks=path.read_text(encoding='utf-8').splitlines()
    seen=set()
    for line in checks:
        code,key=line.split('  ',1)
        assert key not in seen and not Path(key).is_absolute() and '..' not in Path(key).parts
        seen.add(key)
        assert sha(src/key)==code,key
    assert {'verify8.py','evidence/index.html','evidence/freeze.json','evidence/comparison/actions.npz'}<=seen
    print('CONTENT',len(seen),'files')

def dataset(e):
    d=read(e/'data.json')
    assert d['parent']==BASELINE and d['n']==92042 and d['episodes']==152
    assert d['cross_partition_overlap']==0
    assert d['policy']==POLICY==sha(M/'models/online.npz') and d['dino']==DINO
    assert d['sha_mesh']==sha(e/'mesh.npz') and d['split_sha']==sha(M/'split.json')
    assert d['sha_episodes']==sha(M/'evidence/cameras/episodes.csv')
    assert d['sha_streams']==sha(M/'evidence/cameras/streams.csv')
    rr=rows(e/'episodes.csv')
    index={int(x['idx']):x for x in rr}
    assert list(index)==list(range(152))
    offset=0
    streams=[r for r in rows(M/'evidence/cameras/streams.csv') if
            (r['version'],r['series'],r['stream'])==('rig-v2','control','kinect_top_rgb')]
    assert len(streams)==len(rr)==len({x['episode'] for x in rr})
    stream={x['episode']:x for x in streams}
    src={x['id']:x['split'] for x in read(M/'split.json')['scenes'] if x['split']!='reserve_M9'}
    seen={}
    for r in rr:
        key=r['episode']
        assert r['split']==src[r['scene']]
        assert r['pool']==('train' if r['split'] in ('train','train_reserve') else r['split'])
        assert offset==int(r['start']) and int(r['first'])==1440 and int(r['last'])==1440+5*(int(r['n'])-1)
        assert r['stream']==stream[key]['sha256'] and int(stream[key]['fps'])==24
        assert int(r['n'])==int(r['aligned'])==int(stream[key]['frames'])
        assert seen.setdefault(r['stream'],r['pool'])==r['pool']
        offset+=int(r['n'])
    assert offset==92042 and len(seen)==139
    for pool,target in SPLITS.items():
        sample=[r for r in rr if r['pool']==pool]
        record=d['split'][pool]
        assert (len({r['scene'] for r in sample}),len(sample),sum(int(r['n']) for r in sample))==target
        assert sum(int(r['unique_pose_cloth']) for r in sample)==record['unique_states']
        assert len(set(r['stream'] for r in sample))==record['streams']
        assert len({(r['stream'],r['label_sha']) for r in sample})==record['stream_label_pairs']
    assert d['split']['train']['unique_states']==49309
    for kind,pools,expected in [('fit',{'train','validation'},134),('comparison',{'comparison'},18)]:
        dec=rows(e/f'decode_{kind}.csv')
        assert len(dec)==expected
        lookup={}
        for rec in dec:
            r=index[int(rec['idx'])]
            assert r['episode']==rec['episode'] and rec['pool'] in pools
            assert rec['movie_sha']==r['stream'] and int(rec['frames'])==int(r['n'])
            assert lookup.setdefault(rec['movie_sha'],rec['rgb_sha'])==rec['rgb_sha']
    rig=read(e/'calibration.json')
    assert rig['roi']==[420,0,1080] and rig['unit']=='m'
    near(affine(rig['roi'])@rig['K'],rig['K392'])
    near(rig['K392'],[[392,0,195.5],[0,392,195.5],[0,0,1]])
    for name in ('cloth','right_gripper'):assert d['crop'][name]['clipped_fixed']==0
    checks=rows(e/'checks.csv')
    assert len(checks)==19 and all(r['rgb_match']==r['q_match']=='1' and float(r['raw_max_mm'])<.52 for r in checks)
    demo=next(r for r in checks if r['episode']=='teacher/tr00' and int(r['tick'])==4175)
    assert int(demo['row'])==547 and int(demo['visible'])==1360
    assert sum(int(z['mismatches']) for z in rows(e/'bvh.csv'))==0
    print('DATASET',len(index),offset,'streams',len(seen),'aligned',len(checks))
    return index

def learning(e):
    enc=read(e/'encoder.json')
    assert enc['sha256']==DINO
    assert {(r['device'],r['count'],r['different']) for r in enc['results']}=={('cpu',1204224,0),('cuda',1204224,0)}
    draws=read(e/'draws.json')
    assert draws['covered']==draws['unique']==49309 and draws['min_draws']>0
    assert len(draws['epochs'])==50 and all(r['draws']==49312 for r in draws['epochs'])
    sampling=rows(e/'sampling.csv')
    near(sum(float(r['draw_mass']) for r in sampling),1.)
    tr,best,lock,done=[read(e/(n+'.json')) for n in ('training','best','freeze','trained')]
    pilot=read(e/'pilot.json')
    assert len(pilot['rows'])==32 and pilot['curve'][-1]['mean_mm']<pilot['curve'][0]['mean_mm']*.12
    assert tr['model']==4137987 and tr['frozen']==22056576 and tr['batch']==32
    assert lock['dino']==DINO and lock['policy']==POLICY and lock['parent']==BASELINE
    assert lock['comparison']['batch']==1 and lock['calibration']==sha(e/'calibration.json')
    assert lock['inputs']['evidence/mean_bed.npy']==sha(e/'mean_bed.npy')
    for k,h in lock['inputs'].items():
        if k.startswith('evidence/'):assert sha(e.parent/k)==h,k
    for src,hashes in [(HERE,tr['code']),(HERE,lock['code']),(M,lock['m7'])]:
        for k,h in hashes.items():assert sha(src/k)==h,k
    curve=rows(e/'learning.csv')
    assert len(curve)==tr['epochs']==done['epochs']==50 and done['steps']==tr['steps']==77050
    for k,r in enumerate(curve,1):
        assert int(r['epoch'])==k and int(r['steps'])==1541*k
        near(r['mean_mm'],np.mean([float(r[f'va{i:02d}_mm']) for i in range(4)]))
        assert np.isfinite([float(r[x]) for x in ('loss','train_mm','grad_norm','mean_mm')]).all()
    near([curve[2]['lr'],curve[-1]['lr']],[.0003,.000003],1.e-12)
    rec=min(curve,key=lambda r:float(r['mean_mm']))
    assert done['best']==best and lock['epoch']==best['epoch']==int(rec['epoch'])
    assert best['sha256']==lock['weights']==rec['sha256']
    near(lock['validation_mm'],rec['mean_mm'])
    for key in ['invariance','invariance_e01']:
        info=read(e/(key+'.json'))
        assert info['padded_max_mm']<.01 and info['single']['evaluation_batch']==1
    print('TRAIN',len(curve),done['steps'],'best',best['epoch'],best['sha256'])
    return lock

def macro(path,raw,grouped,keys,values,counts):
    groups=defaultdict(list)
    for row in rows(path/(raw+'.csv')):
        for group in ('all',row['group']):
            groups[(group,*(row[k] for k in keys))].append(row)
    seen=set()
    for row in rows(path/(grouped+'.csv')):
        key=(row['group'],*(row[k] for k in keys))
        assert key not in seen
        seen.add(key)
        rr=groups[key]
        valid=[v for v in rr if int(v['n'])>0]
        assert len(rr)==len({r['idx'] for r in rr})==int(row['attempted'])
        assert len(valid)==int(row['episodes']) and len({v['scene'] for v in valid})==int(row['scenes'])
        for f in counts:assert sum(int(v[f]) for v in rr)==int(row[f]),(raw,key,f)
        for f in values:
            by=defaultdict(list)
            for v in valid:
                if v[f] not in BLANK:by[v['scene']].append(float(v[f]))
            if by:near(row[f],avg([avg(a) for a in by.values()]))
            else:assert row[f] in BLANK,(raw,key,f)
        if valid and 'max' in row:near(row['max'],max(float(v['max']) for v in valid))
        if valid and 'worst_mean' in row:near(row['worst_mean'],max(float(v['mean']) for v in valid))
    assert set(groups)==seen,(raw,len(groups),len(seen))
    return len(seen)

def collect(p):
    checks=[
      ('geometry_episodes','geometry',('method','period','part'),('mean','median','p95'),('n','frames','available')),
      ('action_episodes','actions',('method','stage'),('mean','median','p95','delta_x','delta_y','delta_z','angle'),('n','angles')),
      ('visibility_episodes','visibility',('period','part'),('ratio',),('n','count','neither','rescued','visible','self_hidden','robot_hidden','scene_hidden','out_of_view','boundary')),
      ('coverage_episodes','coverage',('method','metric'),('mean','median','p95'),('n','undefined')),
      ('threshold_cases','threshold',('method','state','region'),('mean',),('n','present','missing','undefined','flip','false_pass','false_fail')),
      ('scan_episodes','scan',('method',),('location_mm','vs_selected_mm'),('n','S1','ref_found','pred_found','both','fp','fn','tn','same_edge','true_candidate','blocked_on_truth')),
      ('edge_attempts','edges',('grasp',),('mean','dx','dy','dz','tool_axis_abs','px_shift'),('n',))]
    n=sum(macro(p,*a) for a in checks)
    print('MACRO',p.name,n,'grouped slices')

def geometry(p,index):
    frames=load(p/'frames.npz')
    n=len(frames['tick'])
    rr=[index[i] for i in np.unique(frames['episode'])]
    starts={int(r['idx']):int(r['start'])-int(rr[0]['start']) for r in rr}
    assert sum(int(r['n']) for r in rr)==n
    donors=load(p/'donors.npz')
    d=donors['donor']-donors['row'][0]
    equal(donors['row'],np.arange(n)+int(rr[0]['start']))
    assert d.min()>=0 and d.max()<n
    sh=read(p/'shuffle.json')
    assert sha(p/'donors.npz')==sh['donors_sha256']
    assert len(np.unique(d))==sh['unique_donors']
    assert sh['n']==sh['different_episode']==sh['same_period']==n
    assert (frames['episode'][d]!=frames['episode']).all()
    assert (frames['phase'][d]==frames['phase']).sum()==sh['exact_phase']
    assert ((frames['phase'][d]!=frames['phase'])==(donors['kind']=='period_only')).all()
    material=load(p/'by_material.npz')
    records={(int(r['idx']),r['method'],r['part']):r for r in rows(p/'geometry_episodes.csv') if r['period']=='all'}
    for j,(i,m) in enumerate(zip(material['idx'],material['method'])):
        a=material['values'][j]
        start=starts[i]
        use=slice(start,start+int(index[i]['n']))
        equal(frames['tick'][use],np.arange(1440,int(index[i]['last'])+1,5))
        assert (frames['episode'][use]==i).all()
        near(records[i,m,'all']['mean'],frames[m][use].mean(dtype=float),.0001)
        for part,ids in [('all',np.arange(1891)),('near',np.arange(0,1891,31)),('foot',np.arange(1860,1891)),('policy64',IDS)]:
            z=records[i,m,part]
            assert int(z['n'])==len(ids)*int(index[i]['n'])
            near(z['mean'],a[ids].mean(dtype=float),.002)
        for part in ('near','foot','policy64','grasp1','grasp2'):
            z=records[i,m,part]
            sample=frames[m+'_'+part][use]
            if int(z['n']):near(z['mean'],sample.mean(dtype=float),.0001)
            else:assert np.isnan(sample).all()
    for z in rows(p/'visibility_episodes.csv'):
        nmiss=sum(int(z[k]) for k in ('self_hidden','robot_hidden','scene_hidden','out_of_view','boundary'))
        assert int(z['n'])==nmiss==int(z['neither'])+int(z['rescued'])
        assert int(z['count'])==int(z['visible'])+nmiss
        if nmiss:near(z['ratio'],int(z['rescued'])*100/nmiss)
        if z['period']==z['part']=='all':
            mask=frames['episode']==int(z['idx'])
            assert frames['top_visible'][mask].sum()==int(z['visible'])
            assert frames['head_rescued'][mask].sum()==int(z['rescued'])
    print('GEOMETRY',len(rr),'episodes',n,'frames',sh['exact_phase'],'same-phase donors')

def actions(e,p,index,formal=True):
    net=Policy(M/'models/online.npz')
    assert not net.blind and net.sha==POLICY
    a=load(p/'actions.npz')
    n=len(a['obs'])
    assert a['obs'].shape==(n,232)
    group=np.array([index[k]['group'] for k in a['episode']])
    if formal:assert Counter(group)==Counter(B=967,C=933)
    assert len(set(zip(a['episode'],a['tick'])))==n
    eq=a['truth']
    equal(a['row'],[int(index[k]['start'])+(int(t)-1440)//5 for k,t in zip(a['episode'],a['tick'])])
    near(eq,a['logged'],1e-8)
    b=(group=='B')&np.isfinite(a['issued']).all(1)
    near(a['issued'][b],a['logged'][b],1.e-9)
    template=np.load(e/'mean_bed.npy')[IDS]
    near(a['mean_64'],template[None]+np.zeros_like(a['mean_64']))
    data={(int(r['idx']),r['method'],r['stage']):r for r in rows(p/'action_episodes.csv')}
    audit={(int(r['idx']),int(r['tick']),r['method']):r for r in rows(p/'action_steps.csv')}
    assert len(audit)==n*3
    maximum=0.
    for m in ('truth',*METHODS):
        x=a['obs'].copy()
        if m!='truth':x[:,:192]=a[m+'_64'].reshape(n,192)
        equal(x[:,192:],a['obs'][:,192:])
        # Batched CPU BLAS has a different summation order across platforms.
        err=norm(net(x)-a[m])*1000.
        maximum=max(maximum,float(err.max()))
        assert err.max()<.001,(m,err.max())
        if m=='truth':continue
        dif=(a[m]-eq)*1000.
        delta=norm(dif)
        trace=[audit[int(k),int(t),m] for k,t in zip(a['episode'],a['tick'])]
        near([x['error_mm'] for x in trace],delta)
        for name,v in [('true',eq*1000.),('pred',a[m]*1000.),('diff',dif)]:
            near([[x[name+'_'+ax+'_mm'] for ax in 'xyz'] for x in trace],v)
        for (idx,mode,stage),r in data.items():
            if mode!=m:continue
            phases=STAGES if stage=='all' else REMOVE if stage=='uncover' else RETURN if stage=='cover' else [stage]
            pick=(a['episode']==idx)&np.isin(a['phase'],phases)
            summary(delta[pick],r)
            if pick.any():
                near([r['delta_'+ax] for ax in 'xyz'],dif[pick].mean(0))
                near([r['true_'+ax] for ax in 'xyz'],eq[pick].mean(0)*1000.)
                near([r['pred_'+ax] for ax in 'xyz'],a[m][pick].mean(0)*1000.)
    print('ACTIONS',n,'observations x 4; local BLAS max discrepancy mm',maximum)

def masks(e,p):
    z=load(p/'checkpoints.npz')
    trace=load(p/'coverage.npz')
    calc={(int(i),int(t)):k for k,(i,t) in enumerate(zip(trace['episode'],trace['tick']))}
    counts={(int(x['idx']),x['method']):x for x in rows(p/'own_s0.csv')}
    equal(z['zones'],ZONES)
    regions=load(M/'evidence/regions.npz')
    equal(z['counts'],[len(regions[k+'_xyz']) for k in ZONES])
    pos={(int(i),state):j for j,(i,state) in enumerate(zip(z['episode'],z['state']))}
    assert len(pos)==len(z['tick'])
    ref=[calc[i,t] for i,t in zip(z['episode'],z['tick'])]
    vals={}
    for mode in ('truth',*METHODS):
        per=np.full((len(ref),5),np.nan)
        for q,k in enumerate(ZONES):
            bits=z[mode+'_'+k]
            assert bits.dtype==np.uint8
            for j,(i,state) in enumerate(zip(z['episode'],z['state'])):
                m=bits[j]
                s0=bits[pos[i,'S0']]
                den=int(np.unpackbits(s0).sum())
                assert den==int(counts[i,mode][k+'_base'])
                if q==0:per[j,q]=np.unpackbits(m).sum()*100./z['counts'][0]
                elif den:per[j,q]=np.unpackbits(s0&~m).sum()*100./den
        near(per,trace[mode][ref])
        vals[mode]=np.column_stack((per,per[:,1:].max(1)))
    for r in rows(p/'threshold_cases.csv'):
        k=(int(r['idx']),r['state'])
        if k not in pos:
            assert int(r['missing'])==1 and int(r['n'])==0
            continue
        j=pos[k]
        q=(*ZONES,'max_exposure').index(r['region'])
        a,b=vals['truth'][j,q],vals[r['method']][j,q]
        if not np.isfinite(a+b):
            assert int(r['undefined'])==1
            continue
        near([r['truth_pct'],r['estimate_pct'],r['mean']],[a,b,abs(a-b)])
        lt=(q!=0 or r['state']=='S1')
        th=10 if q else 20 if lt else 90
        assert int(r['threshold'])==th and r['op']==('le' if lt else 'ge')
        ok,est=(a<=th,b<=th) if lt else (a>=th,b>=th)
        assert bool(int(r['flip']))==(ok!=est)
        assert bool(int(r['false_pass']))==(not ok and est)
        assert bool(int(r['false_fail']))==(ok and not est)
    for r in rows(p/'coverage_episodes.csv'):
        i=int(r['idx'])
        mask=trace['episode']==i
        gt=trace['truth'][mask]
        model=trace[r['method']][mask]
        if r['metric']=='max_exposure':
            dev=abs(gt[:,1:].max(1)-model[:,1:].max(1))
        else:
            j=('calf',*PROTECT).index(r['metric'])
            dev=abs(gt[:,j]-model[:,j])
        assert int(r['undefined'])==np.isnan(dev).sum()
        summary(dev[np.isfinite(dev)],r)
    tpl=np.load(e/'mean_bed.npy')
    for r in rows(p/'scan_episodes.csv'):
        if not int(r['rescan']):
            assert not int(r['n']) and not int(r['pred_found'])
            continue
        idx=pos[int(r['idx']),'S1']
        assert int(r['tick'])==z['tick'][idx]
        yes=int(r['ref_found'])
        pred=int(r['pred_found'])
        equal([int(r[k]) for k in ('both','fp','fn','tn')],[yes*pred,(1-yes)*pred,yes*(1-pred),(1-yes)*(1-pred)])
        if pred:
            edge=int(r['edge'])
            assert 1860<=edge<1890
            q=z['truth_mesh'][idx]
            y=tpl if r['method']=='mean' else z[r['method']+'_mesh'][idx]
            def mid(x,v):return x[v:v+2].astype(float).mean(0)
            a,b=mid(q,edge),mid(y,edge)
            near(norm(b-a)*1000.,r['location_mm'])
            near((b-a)*1000.,[r[k] for k in ['dx','dy','dz']])
            if yes:near(norm(b-mid(q,int(r['ref_edge'])))*1000.,r['vs_selected_mm'])
    print('MASKS',len(ref),'checkpoints x 5 regions x 4 meshes; verified thresholds and rescan coordinates')

def attempts(e,p):
    edge=load(p/'edge_witness.npz')
    rec={(int(r['idx']),int(r['grasp'])):r for r in rows(p/'edge_attempts.csv')}
    rig=read(e/'calibration.json')
    for j,(idx,k) in enumerate(zip(edge['idx'],edge['grasp'])):
        r=rec[idx,k]
        assert int(r['attempted']) and int(r['tick'])==edge['tick'][j]
        pts=edge['edge_m'][j]
        T=edge['T'][j]
        pqr=pts.mean(1)
        uv,_=project(pqr,rig['K'],np.linalg.inv(rig['T_bed_optical']))
        near(uv,edge['uv'][j])
        delta=(pqr[1]-pqr[0])*1000.
        near([norm(delta),norm(uv[1]-uv[0]),delta@T[:3,2]],
             [r['mean'],r['px_shift'],r['tool_axis_signed']])
        near([r['dx'],r['dy'],r['dz']],delta)
        assert (r['status']=='bound')==bool(r['bound'])
        if int(r['spans']):
            a,b=(pts[0]-T[:3,3])@T[:3,:3]*1000.
            line=a+((np.array([-8.,0.,8.])-a[0])/(b[0]-a[0]))[:,None]*(b-a)
            near(min(-line[:,2].max(),12+line[:,2].min(),2-abs(line[:,1]).max()),r['margin_mm'])
    assert len(edge['tick'])==sum(int(r['attempted']) for r in rec.values())
    print('ATTEMPTS',len(edge['tick']),'of',len(rec),'including misses')

def contacts(e,p):
    # Match each magnified crop to the correct physical step and reproject all three marks.
    edge=load(p/'edge_witness.npz')
    attempted=rows(p/'edge_attempts.csv')
    expect=[r for r in attempted if r['grasp']=='2' and r['attempted']=='1']
    cropped=read(e/'figures/contacts.json')
    assert len(expect)==len(cropped)==int((edge['grasp']==2).sum())
    assert (e/'figures/contacts.jpg').stat().st_size>0
    rig=read(e/'calibration.json')
    for raw,pic in zip(expect,cropped):
        j,=np.flatnonzero((edge['idx']==int(raw['idx']))&(edge['grasp']==2))
        assert raw['episode']==pic['episode']
        assert 1440+5*pic['frame']==pic['tick']==int(raw['tick'])==edge['tick'][j]
        equal(pic['ids'],edge['ids'][j])
        assert pic['all_inside'] and len(bytes.fromhex(pic['rgb_sha256']))==32
        pts=edge['edge_m'][j]
        xyz=np.stack([pts[:,0],pts.mean(1),pts[:,1]],axis=1)
        uv,_=project(xyz.reshape(-1,3),rig['K'],np.linalg.inv(rig['T_bed_optical']))
        near(uv.reshape(2,3,2),[pic['truth'],pic['estimate']])
        x,y,w,h=pic['crop']
        assert w==130 and h==82 and 0<=x<=1920-w and 0<=y<=1080-h
        equal([x,y],np.rint(uv[1]-[w/2,h/2]))
    print('CLOSE_UP',len(cropped),'same-tick RGB views')

def isolated(e,lock):
    base=e/'standalone'
    a=load(base/'mesh.npz')
    check=read(base/'check.json')
    for name,h in check['outputs'].items():assert sha(base/name)==h
    assert check['files']['frame.png']==check['rgb_sha']==sha(e/'check_4175.png')
    assert check['files']['calibration.json']==sha(e/'calibration.json')
    assert check['weights_sha']==lock['weights'] and check['backbone_sha']==DINO
    assert set(check['files'])==set('frame.png calibration.json dinov2_vits14_pretrain.pth model8.py input8.py infer8.py visual.pt'.split())
    for k in ('model8.py','input8.py','infer8.py'):assert check['files'][k]==sha(HERE/k)
    assert len(check['times_ms'])==check['measured']==120
    near(np.quantile(check['times_ms'],[.5,.95]),[check['median_ms'],check['p95_ms']])
    assert check['single_vs_offline_max_mm']==0
    equal(a['ids'],np.arange(1891))
    equal(a['faces'],load(e/'mesh.npz')['faces'])
    assert a['faces'].shape==(3600,3) and a['vertices'].shape==(1891,3)
    t=a['T_bed_optical']
    near(a['camera']@t[:3,:3].T+t[:3,3],a['vertices'])
    obj=(base/'blanket.obj').read_text(encoding='ascii').splitlines()
    equal(a['vertices'],np.array([r.split()[1:] for r in obj if r.startswith('v ')],dtype='f'))
    equal(a['faces'],np.array([r.split()[1:] for r in obj if r.startswith('f ')],dtype='i')-1)
    re=read(e/'refocus/sensitivity.json')
    assert re['matched']==re['different']==7 and not re['selection'] and not re['aggregate']
    assert re['weights']==lock['weights']
    near(re['to_f'],1.03*re['from_f'])
    changes=rows(e/'refocus/frames.csv')
    equal([int(r['tick']) for r in changes],np.arange(4160,4195,5))
    assert all(r['original_rgb']!=r['replacement_rgb'] for r in changes)
    trial=load(e/'refocus/example.npz')
    equal(trial['base'],a['vertices'])
    time=read(e/'latency.json')
    call=rows(e/'latency.csv')
    assert len({r['tick'] for r in call})==time['identical']==120 and time['weights']==lock['weights']
    near(np.quantile([float(r['ms']) for r in call],[.5,.95]),[time['median_ms'],time['p95_ms']])
    print('ISOLATED',len(a['vertices']),len(a['faces']),'median/P95 ms',check['median_ms'],check['p95_ms'])
    return a['vertices']

def video(path,info,decode=False):
    assert sha(path)==info['sha256'] and path.stat().st_size==info['bytes']
    assert info['fps']==24
    if decode:
        cmd=['ffprobe','-v','error','-show_streams','-show_frames','-show_entries',
             'stream=time_base,width,height,codec_type,codec_name:frame=pts','-of','json',str(path)]
        ff=json.loads(subprocess.check_output(cmd))
        assert len(ff['streams'])==1
        s=ff['streams'][0]
        assert s['codec_name']=='h264' and (s['width'],s['height'])==(info['width'],info['height'])
        num,den=map(int,s['time_base'].split('/'))
        assert len(ff['frames'])==info['frames']
        equal(np.asarray([int(f['pts'])*24*num for f in ff['frames']]),np.arange(info['frames'])*den)

def gallery(e,index,one,decode=False):
    files=read(e/'films.json')
    data=data_script(e/'moments.js','M8DATA')
    numbers=data_script(e/'numbers.js','M8NUMBERS')
    assert not numbers['trial'] and len(data['cases'])==19
    for name,series in numbers.items():
        if name=='trial':continue
        table=rows(e/'comparison'/(name+'.csv'))
        assert len(table)==len(series)
        for a,b in zip(series,table):
            for k,v in b.items():
                if not v:assert a[k] is None
                elif type(a[k])==str:assert a[k]==v
                else:assert float(a[k])==float(v)
    def blob(s,dt):return np.frombuffer(base64.b64decode(s,validate=True),dt)
    equal(blob(data['faces'],'<u2').reshape(3600,3),load(e/'mesh.npz')['faces'])
    equal(data['ids'],IDS)
    counts=movies=0
    media=e/'media'
    by={v['episode']:v for v in index.values()}
    subjects={s['ep'] for s in data['cases']}
    assert subjects=={'teacher/tr00'}|{k for k,r in by.items() if r['pool']=='comparison'}
    region=load(e/'comparison/frames.npz')
    scan=load(e/'comparison/checkpoints.npz')
    actions=load(e/'comparison/actions.npz')
    calls={(int(i),int(t)):j for j,(i,t) in enumerate(zip(actions['episode'],actions['tick']))}
    edges=load(e/'comparison/edge_witness.npz')
    worst=max([x for x in rows(e/'comparison/peaks.csv') if x['method']=='rgb'],key=lambda x:float(x['mean']))
    for case in data['cases']:
        slug=case['slug']
        source=by[case['ep']]
        idx=int(source['idx'])
        n=case['frames']
        assert n==int(source['n'])==len(case['curve']) and case['passed']==int(source['passed'])
        if case['ep']==worst['episode']:
            assert case['public'] and case['focus']==int(worst['tick'])
        if slug!='demo':
            near([k[0] for k in case['curve']],region['rgb'][region['episode']==idx],.00051)
            for j,(_,v) in enumerate(case['curve']):
                i=calls.get((idx,1440+5*j))
                if i is None:assert v is None
                else:near(v,norm(actions['truth'][i]-actions['rgb'][i])*1000.,.000051)
        if case['public']:
            proof=files[slug]
            assert proof['source']['episode']==case['ep']
            assert proof['review']['frames']==proof['original']['frames']==n
            movie=media/(slug+'.mp4')
            video(movie,proof['review'],decode)
            trace=rows(media/(slug+'.csv'))
            equal([int(r['tick']) for r in trace],1440+np.arange(n)*5)
            near([float(r['mean']) for r in trace],[x[0] for x in case['curve']],.00051)
            pair=read(media/(slug+'-pair.json'))
            assert pair['tick']==case['pair'] and pair['episode']==case['ep']
            assert pair['top']+pair['head_only']+pair['neither']==pair['count']
            assert (media/f"{slug}-{case['focus']}.jpg").exists()
            assert (media/(slug+'-pair.jpg')).exists()
            movies+=1
        for frame in case['data']:
            i,t=frame['index'],frame['tick']
            assert t==1440+5*i
            q,x=blob(frame['vertices'],'<f4').reshape(2,1891,3)
            tag=blob(frame['tags'],'u1').reshape(2,1891)
            assert tag.max()<6
            d=1000*norm(x-q)
            near(frame['full'],[d.mean(),np.quantile(d,.95),d[::31].mean(),d[-31:].mean(),d[IDS].mean()],.0001)
            assert frame['maximum']==d.argmax()
            near(frame['full'][0],case['curve'][i][0],.00051)
            if not case['public']:assert case['stills'] and (media/'frames'/f'{slug}-{t}.webp').exists()
            if slug=='demo':
                if t==4175:
                    equal(x,one)
                    assert (tag[0]==0).sum()==1360 and frame['mark']==[1865,1866]
            else:
                hit=(scan['episode']==idx)&(scan['tick']==t)
                if hit.any():
                    equal(scan['truth_mesh'][hit][0],q);equal(scan['rgb_mesh'][hit][0],x)
                closing=(edges['idx']==idx)&(edges['tick']==t)
                if closing.any():
                    ids=edges['ids'][closing][0]
                    equal(edges['edge_m'][closing][0],np.stack([q[ids],x[ids]]))
                if (idx,t) in calls:
                    j=calls[(idx,t)]
                    equal(q[IDS],actions['obs'][j,:192].reshape(64,3))
                    equal(x[IDS],actions['rgb_64'][j])
                    near(frame['action']['actual'],actions['truth'][j]*1000.)
                    near(frame['action']['estimate'],actions['rgb'][j]*1000.)
            counts+=1
    assert movies>=5
    print('REVIEW',len(subjects),'episodes',counts,'keyframes',movies,'videos')

def full_archive(e,index,root,lock,decode):
    for k,h in lock['inputs'].items():assert sha(root/k)==h,k
    bundle=read(e/'inference_bundle.json')
    assert sha(root/'portable/M8_single.zip')==bundle['sha256']
    assert sha(root/'weights/visual.pt')==bundle['files']['visual.pt']
    for item in rows(e/'learning.csv'):
        assert item['sha256']==sha(root/f"learn/e{int(item['epoch']):02d}.pt")
    assert lock['weights']==sha(root/'weights/visual.pt')
    originals=read(e/'archive.json')
    for k,item in originals['retained'].items():
        assert sha(root/k)==item['sha256'] and item['bytes']==(root/k).stat().st_size,k
    q=np.load(root/'truth.npy','r')
    d=load(root/'dataset.npz')
    assert q.shape==(92042,1891,3)
    a=np.zeros((1891,3),float)
    for i in range(0,55681,256):
        j=min(55681,i+256)
        a+=q[i:j][d['unique'][i:j]].sum(0,dtype=float)
    equal((a/d['unique'][:55681].sum()).astype('f'),np.load(e/'mean_bed.npy'))
    o=Path(originals['m7'])
    cam=Path(originals['sensors'])
    for i,r in index.items():
        assert r['pool'] in SPLITS
        k=r['episode']
        v=cam/'rig-v2/control'/k
        assert sha(v/'observations/kinect_top_rgb.mp4')==r['stream']
        assert sha(o/k/'frames.npz')==r['frames_npz_sha']
        s=load(v/'labels/state.npz')
        sl=slice(int(r['start']),int(r['start'])+int(r['n']))
        equal(s['tick'],d['tick'][sl]);equal(s['cloth_sha256'],d['qhash'][sl])
        equal(s['cloth_sha256'],[digest(u) for u in q[sl]])
        equal(load(v/'index.npz')['kinect_top_rgb_tick'],s['tick'])
    for pool in ('demo','validation','comparison'):
        base=root/pool
        proof=read(base/'inference.json')
        assert proof['sha256']==sha(base/'prediction.npy')
        assert proof['training_sha']==lock['weights'] and proof['batch']==1
        n=proof['frames']
        start=proof['start']
        pred=np.load(base/'prediction.npy','r')
        assert pred.shape==(n,1891,3)
        metrics=load(base/'frames.npz')
        equal(metrics['tick'],d['tick'][start:start+n])
        if pool!='demo':
            donor=load(base/'donors.npz')['donor']-start
            shuffled=np.load(base/'shuffled_prediction.npy','r')
            assert read(base/'shuffle.json')['sha256']==sha(base/'shuffled_prediction.npy')
        for j in range(0,n,256):
            sl=slice(j,min(n,j+256))
            if pool!='demo':equal(shuffled[sl],pred[donor[sl]])
            dist=norm(pred[sl]-q[start+j:start+sl.stop])*1000.
            near(metrics['rgb'][sl],dist.mean(1),.0001)
            near(metrics['rgb_p95'][sl],np.quantile(dist,.95,axis=1),.0001)
            near(metrics['rgb_policy64'][sl],dist[:,IDS].mean(1),.0001)
    for name,proof in read(e/'films.json').items():
        video(root/'films'/(name+'.mp4'),proof['original'],decode)
    print('SERVER_ARCHIVE',len(originals['retained']),'artifacts, 92042 source rows, 50 checkpoints')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path,default=HERE/'evidence')
    p.add_argument('--archive',type=Path,help='original M8 result directory on the server')
    p.add_argument('--decode',action='store_true',help='decode H.264 and check all presentation times with ffprobe')
    args=p.parse_args()
    if not __debug__:raise RuntimeError('Run without -O. Validation uses assertions.')
    e=args.evidence.resolve()
    if e==HERE/'evidence':content_manifest(HERE)
    else:assert args.archive and e==args.archive.resolve()/'evidence'
    index=dataset(e)
    lock=learning(e)
    for name in ('validation','comparison'):
        p=e/name
        inf=read(p/'inference.json')
        assert inf['training_sha']==lock['weights'] and inf['batch']==1
        assert inf['dino_sha']==DINO and inf['rig']==lock['calibration']
        assert inf['frames']==SPLITS[name][-1] and inf['tail_padding']==0
        sh=read(p/'shuffle.json')
        assert sh['ordered_sha256']==inf['sha256'] and sh['max_difference_mm']==0
        collect(p)
        geometry(p,index)
    p=e/'comparison'
    actions(e,p,index)
    masks(e,p)
    attempts(e,p)
    contacts(e,p)
    from heights8 import check as assess_heights
    assess_heights(p,e/'figures/heights.csv')
    one=isolated(e,lock)
    gallery(e,index,one,args.decode)
    if args.archive:full_archive(e,index,args.archive,lock,args.decode)
    print('M8_VERIFIED',lock['weights'])

if __name__=='__main__':main()
