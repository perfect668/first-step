"""Check the exposure->state join and freeze a training-only crop. CPU, no training."""
from concurrent.futures import ThreadPoolExecutor
import hashlib, time
from common8 import *
from input8 import affine, project, calibration

def aligned(rec):
    name=rec['episode']
    p=camdir(name)
    src=O/name
    n=rec['n']
    movie=p/'observations/kinect_top_rgb.mp4'
    assert sha(movie)==rec['stream']
    assert sha(src/'frames.npz')==read(src/'record.json')['frames_sha256']
    idx=load(p/'index.npz')
    f=load(src/'frames.npz')
    state=load(p/'labels/state.npz')
    pose=load(p/'calibration/poses.npz')
    K=pose[TOP+'_K']
    T=pose[TOP+'_T_bed_optical'][0]
    t=f['tick']
    assert len(t)==n and t[0]==rec['first']==1440 and t[-1]==rec['last']
    assert (np.diff(t)==5).all()
    v=[row for row in rows(p/'frames.csv') if row['stream']==TOP]
    assert len(v)==n
    np.testing.assert_array_equal([int(x['frame']) for x in v],np.arange(n))
    for a in [idx[TOP+'_state'],[int(x['state']) for x in v]]:
        np.testing.assert_array_equal(a,np.arange(n))
    for b in [idx[TOP+'_tick'],idx['tick'],idx['control'],pose['tick'],state['tick'],
              [int(x['tick']) for x in v],idx[TOP+'_source_frame']*5,[int(x['source_frame'])*5 for x in v]]:
        np.testing.assert_array_equal(b,t)
    for b in [idx[TOP+'_stamp'],[float(x['timestamp_s']) for x in v],state['time_s']]:
        np.testing.assert_allclose(b,t/120,atol=1e-12,rtol=0)
    for b in ('j','gap','tip','ids','count','phase'):
        np.testing.assert_array_equal(f[b],state[b])
    assert (pose[TOP+'_T_bed_optical']==T).all()
    assert not any(read(p/'calibration/cameras.json')['devices']['kinect_top']['rgb']['distortion']['coefficients'])
    q=f['q']
    assert q.shape==(n,1891,3) and np.isfinite(q).all()
    qhash=np.array([digest(x) for x in q])
    np.testing.assert_array_equal(qhash,state['cloth_sha256'])
    # Inputs before video encoding are identical if these fields are identical
    # for this scene and lighting. No episode label or time enters the network.
    pair=np.array([digest(x,j,g) for x,j,g in zip(q,f['j'],f['gap'])])
    with np.load(src/'mesh.npz') as mesh: topo=digest(*(mesh[k] for k in ('faces','near','far','foot','head')))
    return dict(tick=t,phase=f['phase'],j=f['j'],tip=f['tip'],gap=f['gap'],ids=f['ids'],
        count=f['count'],qhash=qhash,pair=pair),q,K,T,topo

def bounds(x):
    return np.c_[x.min(1),x.max(1)]

def training_area(q,j,gap,K,T):
    from scipy.spatial import ConvexHull
    from motion import Kinematics
    from audit import forward
    from assets import visuals
    kin=Kinematics(read(O/'teacher/tr00/config.json'))
    bodies={}
    for name,v,_ in visuals(kin.r):
        if name.startswith('R_gripper_'):
            p=np.unique(v.reshape(-1,3),axis=0)
            bodies[name]=p[ConvexHull(p).vertices]
    assert len(bodies)==3
    W=np.linalg.inv(T)
    cloth,claw=[],[]
    for i in range(0,len(j),320):
        s=slice(i,i+320)
        uv,z=project(q[s],K,W)
        assert z.min()>0
        cloth.append(bounds(uv))
        a=forward(kin,j[s],gap[s])
        pixels=[]
        for name,x in bodies.items():
            t=a[name]
            uv,z=project(x@t[:,:3,:3].transpose(0,2,1)+t[:,None,:3,3],K,W)
            assert z.min()>0
            pixels.append(uv)
        claw.append(bounds(np.concatenate(pixels,1)))
    cloth,claw=np.vstack(cloth),np.vstack(claw)
    both=np.vstack([cloth,claw])
    lo=np.floor(both[:,:2].min(0)).astype(int)
    hi=np.ceil(both[:,2:].max(0)).astype(int)
    # Fixed canvas. Keep the complete original vertical FOV in case the
    # training arm approaches a boundary, pad only outside of the sensor.
    lo=np.maximum([0,0],lo)
    hi=np.minimum([1919,1079],hi)
    margin=32
    side=int(np.ceil(max(1080,(hi-lo+1).max()+2*margin)/32)*32)
    x=int((hi[0]+lo[0]+1-side)//2)
    y=(1080-side)//2
    roi=[x,y,side]
    def describe(box):
        def miss(r):
            a,b,d=r
            return int(((box[:,0]<a-.5)|(box[:,1]<b-.5)|(box[:,2]>=a+d-.5)|(box[:,3]>=b+d-.5)).sum())
        return dict(min_uv=box[:,:2].min(0),max_uv=box[:,2:].max(0),
            clipped_centre=miss([420,0,1080]),clipped_fixed=miss(roi),
            outside_sensor=int(((box[:,0]<-.5)|(box[:,1]<-.5)|(box[:,2]>=1919.5)|(box[:,3]>=1079.5)).sum()))
    old=[420,0,1080]
    if not (describe(cloth)['clipped_centre'] or describe(claw)['clipped_centre']):
        roi=old
    detail=dict(training_frames=len(j),centre=old,roi=roi,pad_px=margin,cloth=describe(cloth),right_gripper=describe(claw))
    return calibration(K,T,1920,1080,roi,'rig-v2'),detail

def main():
    start=time.time()
    A.mkdir(parents=True,exist_ok=True)
    C.mkdir(parents=True,exist_ok=True)
    assert sha(POLICY)==POLICY_SHA and sha(DINO)==DINO_SHA
    rr=captures()
    dump(R/'episodes.json',rr)
    n=sum(r['n'] for r in rr)
    q=np.lib.format.open_memmap(R/'truth.npy','w+',dtype='f4',shape=(n,1891,3))
    states=defaultdict(list)
    seen,split_of_q,split_of_stream={},{},{}
    unique=np.zeros(n,bool)
    audit=[]
    base=load(O/'teacher/tr00/mesh.npz')
    assert base['rest'].shape==(1891,3) and base['faces'].shape==(3600,3)
    np.savez_compressed(A/'mesh.npz',**base)
    with ThreadPoolExecutor(max_workers=5) as pool:
        for r,(state,xyz,k,t,topo) in zip(rr,pool.map(aligned,rr),strict=True):
            if r['idx']==0:
                K,T,faces=k,t,topo
            np.testing.assert_array_equal(K,k)
            np.testing.assert_array_equal(T,t)
            assert topo==faces
            sl=indices(r)
            q[sl]=xyz
            p=r['pool']
            for key,v in state.items():
                states[key].append(v)
            for i,(qh,sig) in enumerate(zip(state['qhash'],state['pair'])):
                assert split_of_q.setdefault(qh,p)==p
                assert split_of_stream.setdefault(r['stream'],p)==p
                ix=r['start']+i
                prev=seen.setdefault(sig,ix)
                unique[ix]=(ix==prev)
            rec=read(O/r['episode']/'record.json')
            labels=digest(state['qhash'],state['tick'])
            audit.append({**r,'label_sha':labels,'frames_npz_sha':rec['frames_sha256'],
                          'unique_pose_cloth':int(unique[sl].sum()),'aligned':len(xyz)})
            if r['idx']%20==0: print('checked',r['idx'],r['episode'],round(time.time()-start,1),flush=True)
    q.flush()
    a={k:np.concatenate(v) for k,v in states.items()}
    a['ei']=np.repeat([r['idx'] for r in rr],[r['n'] for r in rr])
    a['period']=np.array([period(s) for s in a['phase']])
    a['unique']=unique
    np.savez(R/'dataset.npz',**a)
    summary={}
    for pool in SPLITS:
        s=[x for x in audit if x['pool']==pool]
        ix=slice(s[0]['start'],s[-1]['start']+s[-1]['n'])
        summary[pool]=dict(scenes=len(set(x['scene'] for x in s)),episodes=len(s),
            frames=sum(x['n'] for x in s),streams=len(set(x['stream'] for x in s)),
            stream_label_pairs=len(set((x['stream'],x['label_sha']) for x in s)),
            unique_cloth=len(set(a['qhash'][ix])),unique_states=int(unique[ix].sum()),
            failed_episodes=sum(1-x['passed'] for x in s),stages=dict(Counter(a['period'][ix])))
    trn=summary['train']['frames']
    cal,crop=training_area(q[:trn],a['j'][:trn],a['gap'][:trn],K,T)
    dump(R/'calibration.json',cal)
    dump(A/'calibration.json',cal)
    names=defaultdict(list)
    for x in audit:
        names[x['stream']].append(x)
    duplicate=[dict(stream=k,labels=len(set(d['label_sha'] for d in v)),episodes=[d['episode'] for d in v])
               for k,v in names.items() if len(v)>1]
    table(A/'episodes.csv',audit)
    result=dict(parent=PARENT,policy=sha(POLICY),dino=sha(DINO),dino_url=DINO_URL,
        split_sha=sha(M/'split.json'),n=n,episodes=len(rr),unique_streams=len(names),
        sha_episodes=sha(M/'evidence/cameras/episodes.csv'),sha_streams=sha(M/'evidence/cameras/streams.csv'),
        sha_mesh=sha(A/'mesh.npz'),sha_labels=sha(R/'dataset.npz'),sha_xyz=sha(R/'truth.npy'),
        cross_partition_overlap=0,split=summary,duplicates=duplicate,crop=crop,
        elapsed_s=time.time()-start)
    dump(A/'data.json',result)
    print('CROP',crop,'SUMMARY',summary,'DONE',round(result['elapsed_s'],1),flush=True)
if __name__=='__main__':main()
