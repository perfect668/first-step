"""Evaluate true visibility; never imported by the image regressor."""
import ctypes as ct
import argparse, subprocess, time
from common8 import *
from camera_check7 import physical_scene,hit_test,Render
from audit import forward
from motion import Kinematics

DEVICES=['kinect_top','orbbec_head']

class Rays8:
    def __init__(self,model):
        path=R/'visibility8.so'
        subprocess.run(['g++','-fopenmp','-O3','-std=c++17','-fPIC','-shared',str(E/'visibility8.cc'),'-o',str(path)],check=True)
        g=self.g=ct.CDLL(str(path))
        pt,I=ct.c_void_p,ct.c_int
        g.init8.restype=pt
        g.push8.argtypes=[pt,pt,pt,I]
        g.push8.restype=None
        g.drop8.argtypes=[pt]
        g.drop8.restype=None
        g.trace8.argtypes=[pt,pt,pt,I,I,I,pt,pt,pt,pt,ct.c_double,I,pt,pt]
        g.trace8.restype=None
        self.ptr=g.init8()
        self.hold=[]
        n=0
        vert,tri=[],[]
        for v,f in model.static:
            vert.append(v[:,:3])
            tri.append(f+n)
            n+=len(v)
        self.add(np.vstack(vert),np.vstack(tri))
        self.names=[]
        for name,v,k in model.rig.links:
            self.names.append(name)
            self.add(v,k[1])
        self.kin=Kinematics(model.room.cfg)
        self.faces=np.ascontiguousarray(model.room.faces,'i')
        self.size=np.array([[model.config['devices'][d]['rgb'][k] for k in ['width','height']] for d in DEVICES],'i')
        self.near=model.config['render']['near_clip_m']
        self.fov=model.config['devices']
        assert all(not any(self.fov[k]['rgb']['distortion']['coefficients']) for k in DEVICES)
    def add(self,v,f):
        a=np.ascontiguousarray(v,np.float64)
        b=np.ascontiguousarray(f,'i')
        assert a.shape[1]==b.shape[1]==3 and b.min()>=0 and b.max()<len(a)
        self.hold.extend((a,b))
        self.g.push8(self.ptr,a.ctypes.data,b.ctypes.data,len(b))
    def close(self):
        self.g.drop8(self.ptr)
        self.hold.clear()
    def trace(self,q,cal,j,gap,jobs):
        f=self.faces
        link=forward(self.kin,j,gap)
        local=np.ascontiguousarray(np.linalg.inv(np.stack([link[k] for k in self.names],1)),np.float64)
        K=np.ascontiguousarray(np.stack([cal[d+'_rgb_K'] for d in DEVICES]),np.float64)
        ext=np.ascontiguousarray(np.stack([cal[d+'_rgb_T_bed_optical'] for d in DEVICES],1),np.float64)
        q=np.ascontiguousarray(q,np.float64)
        assert local.shape==(len(q),len(self.names),4,4) and ext.shape==(len(q),2,4,4)
        assert q.shape[1:]==(1891,3) and K.shape==(2,3,3)
        tag=np.empty((len(q),2,1891),'u1')
        gap=np.empty_like(tag,dtype='f')
        self.g.trace8(self.ptr,q.ctypes.data,f.ctypes.data,len(f),q.shape[1],len(q),
            K.ctypes.data,ext.ctypes.data,self.size.ctypes.data,local.ctypes.data,self.near,
            jobs,tag.ctypes.data,gap.ctypes.data)
        assert tag.max()<=5 and np.nanmin(gap)>-2.01e-5
        return tag,gap

def original(model,q,i):
    scene=physical_scene(model,q,i)
    data=hit_test(scene,model.config,model.cal,i)
    out=[]
    for dev in DEVICES:
        r=data[dev+'_rgb']
        names=r['blocker'][:1891]
        tag=np.where(r['line_of_sight'][:1891],0,np.select(
            [~r['in_fov'][:1891],names=='cloth',np.isin(names,['finger','wrist','arm','robot']),
             names=='background'],[4,1,2,5],default=3))
        out.append(tag)
    return np.stack(out)

def run(pool,jobs,check):
    if pool=='comparison': assert (A/'freeze.json').exists()
    begin=time.perf_counter()
    data=load(R/'dataset.npz')
    q=np.load(R/'truth.npy','r')
    rr=read(R/'episodes.json')
    src=O/'teacher/tr00'
    cfg=read(camdir('teacher/tr00')/'calibration/cameras.json')
    model=Render(src,cfg,dict(j=data['j'][:759],gap=data['gap'][:759]))
    tracer=Rays8(model)
    print('BVH_READY',round(time.perf_counter()-begin,2),flush=True)
    if check:
        mask,sep=tracer.trace(q[:759],model.cal,data['j'][:759],data['gap'][:759],jobs)
        print('TRACK_READY',time.perf_counter()-begin,flush=True)
        result=[]
        for row in rows(A/'demo.csv'):
            i=int(row['row'])
            truth=original(model,q[i],i)
            for eye in range(2):
                delta=truth[eye]!=mask[i,eye]
                result.append(dict(tick=row['tick'],eye=DEVICES[eye],visible=(mask[i,eye]==0).sum(),
                                   reference=(truth[eye]==0).sum(),mismatches=delta.sum()))
                if eye==0:assert (truth[eye]==0).sum()==int(row['visible'])
                if delta.any():
                    print('difference',i,eye,np.flatnonzero(delta)[:12],flush=True)
        table(A/'bvh.csv',result)
        assert sum(x['mismatches'] for x in result)<=2
        print('RAY_COMPARISON',sum(x['mismatches'] for x in result),len(result)*1891,flush=True)
    dest=R/'visibility'
    dest.mkdir(exist_ok=True)
    records=[]
    total=0
    for r in rr:
        if pool=='demo' and r['episode']!='teacher/tr00' or pool!='demo' and r['pool']!=pool:continue
        k=r['episode']
        p=camdir(k)
        for dev in DEVICES:
            assert read(p/'calibration/cameras.json')['devices'][dev]==cfg['devices'][dev]
        cal=load(p/'calibration/poses.npz')
        sl=indices(r)
        np.testing.assert_array_equal(cal['tick'],data['tick'][sl])
        tag,gap=tracer.trace(q[sl],cal,data['j'][sl],data['gap'][sl],jobs)
        target=dest/f"{r['idx']:03d}.npz"
        np.savez_compressed(target,tag=tag,tick=cal['tick'],separation_m=gap)
        total+=len(tag)
        records.append(dict(idx=r['idx'],episode=k,sha=sha(target),frames=len(tag),
                     **{f'{d}_{a}':(tag[:,i]==a).sum() for i,d in enumerate(DEVICES) for a in range(6)}))
        print(k,total,round(time.perf_counter()-begin,1),flush=True)
    tracer.close()
    table(A/f'rays_{pool}.csv',records)
    print('VISIBILITY_OK',pool,total,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pool',choices=['demo','train','validation','comparison'])
    p.add_argument('--jobs',type=int,default=6)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    run(a.pool,a.jobs,a.check)
