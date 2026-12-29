"""Read-only inventory of the upstream snapshots. Never writes to O, RGBD, R or H9."""
import sys, os, time, subprocess, shutil
from collections import Counter
from pathlib import Path
import numpy as np
from common9 import BASE, M, E, N, Z, R, O, RGBD, read, sha, dump, load, hashes, table, utc
from queue9 import atomic
from freeze9 import files
D=Path(__file__).resolve().parent
OLD=Path(os.environ['H9'])
VIEWS=('kinect_top_rgb','kinect_top_depth','orbbec_head_rgb','orbbec_head_depth')
def baseline():
    assert Z!=OLD and Z.name.startswith('m9_rgbd_')
    base=read(D/'base.json')
    source=base['source']
    changes=[k for k,v in source.items() if not (BASE/k).is_file() or sha(BASE/k)!=v]
    print('Upstream',base['commit'],len(source),'differences',changes,flush=True)
    assert not changes,changes
    assert read(OLD/'freeze.json')['source']==files()
    model=hashes()
    return dict(base=base['commit'],sources=len(source),weights=model)
def check():
    start=time.monotonic()
    result=baseline()
    before={'m9/'+k:sha(OLD/k) for k in ['eye.json','freeze.json','progress.json','post_progress.json','completed_m9.json','queue/ended.json','morning_report.md','lib/separate9.so']}
    assert not (OLD/'eye.sock').exists()
    result['upstream']=before
    result['start']=utc()
    result['workspace']=str(BASE.parent)
    result['machine']={k:subprocess.check_output(cmd,text=True).strip() for k,cmd in {
        'sim':['python','-V'],'vision':[os.environ['TRAIN_PY'],'-V'],
        'gpu':['nvidia-smi','--query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version','--format=csv,noheader'],
        'disk':['df','-h','.', '/dev/shm'],'jobs':['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader']}.items()}
    result.update(sim=sys.executable,vision=os.environ['TRAIN_PY'],server_git=(BASE/'.git').exists())
    hist=read(OLD/'post_progress.json')
    assert len(list((OLD/'normal').glob('*/*/complete.json')))==80 and hist['supplement']['pairs']==110
    assert read(OLD/'dev/m91/ledger.json')['complete']==26
    result.update(history={'normal':80,'branches':26,'m92_pairs':110,'blocks':len(list((OLD/'revision/blocks').glob('*.json')))})
    m8=read(E/'evidence/freeze.json')
    for k,v in m8['inputs'].items():assert sha(R/k)==v,k
    result['m8']=m8['inputs']
    print('M8 frozen inputs OK',len(m8['inputs']),flush=True)
    a=load(R/'dataset.npz')
    gt=np.load(R/'truth.npy','r')
    assert gt.shape==(92042,1891,3)
    eps=read(R/'episodes.json')
    seen={}
    rows=[]
    t0=0
    import optics7
    from simulation import config
    from audit import forward
    from motion import Kinematics
    kin=Kinematics(config())
    cfg=optics7.settings()
    for ep in eps:
        key,split=ep['episode'],ep['pool']
        assert seen.setdefault(ep['scene'],split)==split
        j=ep['idx']
        s=slice(ep['start'],ep['start']+ep['n'])
        assert s.start==t0
        t0=s.stop
        folder=RGBD/'rig-v2/control'/key
        p=O/key
        capture=read(folder/'capture_complete.json')
        assert capture['episode']==key and capture['version']=='rig-v2'
        total=0
        for rel,digest in capture['files'].items():
            f=folder/rel
            assert sha(f)==digest,f
            total+=f.stat().st_size
        assert read(folder/'calibration/cameras.json')==cfg
        cal=load(folder/'calibration/poses.npz')
        index=load(folder/'index.npz')
        with np.load(p/'frames.npz') as frames:
            for k in ['j','tick','tip','gap','count','ids']:
                np.testing.assert_array_equal(frames[k],a[k][s])
            np.testing.assert_array_equal(gt[s],frames['q'])
        t=a['tick'][s]
        np.testing.assert_array_equal(t,cal['tick'])
        np.testing.assert_array_equal(t,np.arange(1440,ep['last']+1,5))
        links=forward(kin,a['j'][s],a['gap'][s])
        np.testing.assert_allclose(cal['T_bed_Head_link'],links['Head_link'],rtol=0,atol=2e-12)
        for label in VIEWS:
            v=capture['streams'][label]
            assert v['frames']==len(t) and v['missing']==0
            np.testing.assert_array_equal(index[label+'_tick'],t)
            np.testing.assert_allclose(index[label+'_stamp'],t/120,atol=1e-12,rtol=0)
            dev,c=label.rsplit('_',1)
            spec=cfg['devices'][dev]
            T=np.asarray(spec['mount']['T_parent_rgb'])
            if dev=='orbbec_head':T=links['Head_link']@T
            if c=='depth':T=T@spec['stereo']['T_rgb_depth']
            np.testing.assert_allclose(cal[label+'_T_bed_optical'],np.broadcast_to(T,(len(t),4,4)),rtol=0,atol=2e-12)
        rows.append(dict(episode=key,scene=ep['scene'],pool=split,frames=len(t),unique=int(a['unique'][s].sum()),
                    streams=4,bytes=total,receipt=sha(folder/'capture_complete.json'),poses=capture['files']['calibration/poses.npz'],
                    frames_sha=sha(p/'frames.npz'),events_sha=sha(p/'events.json'),visibility_sha=sha(R/'visibility'/f'{j:03d}.npz')))
        if len(rows)%10==0: print('checked',len(rows),t0,round(time.monotonic()-start,2),flush=True)
    pools={k:dict(scenes=list(seen.values()).count(k),episodes=sum(x['pool']==k for x in rows),**{col:sum(x[col] for x in rows if x['pool']==k) for col in ['frames','unique','bytes']}) for k in ['train','validation','comparison']}
    assert t0==len(gt) and len(rows)==152
    assert [p['scenes'] for p in pools.values()]==[48,4,6] and pools['train']['unique']==49309,pools
    result.update(pools=pools,elapsed=time.monotonic()-start,finished=utc())
    table(Z/'inventory.csv',rows)
    atomic(Z/'inventory.json',result)
    print(pools)
if __name__=='__main__':check()
