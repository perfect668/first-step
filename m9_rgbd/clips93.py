"""Same-state raw validation clips. Render only after physics, no trajectory edits.
Four synchronized native arrays, separated from all scoring sidecars.
"""
from pathlib import Path
import argparse, time, os
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from forks93 import catalogue,ccmd,lift_commands,COUNT
from common9 import array_sha,O,Z,RGBD,read,load,digest,sha,dump
from queue9 import lock
from rig93 import *
from streams7 import zpack,zunpack,DepthReader

def write_images(path,images):
    a=np.concatenate([images[k].view('u1').reshape(-1) for k in CHANNELS])
    with path.open('wb') as f:f.write(zpack(a,4))
def read_images(path):
    nbytes=[int(np.prod(SIZE[k]))*(1 if k in (TR,HR) else 2) for k in CHANNELS]
    a=zunpack(path.read_bytes(),sum(nbytes))
    start=0
    data={}
    for k,n in zip(CHANNELS,nbytes):
        data[k]=a[start:start+n].view('u1' if k in (TR,HR) else '<u2').reshape(SIZE[k])
        start+=n
    return data

@lru_cache(1)
def renderer():
    src=O/'teacher/tr00'
    with np.load(src/'frames.npz') as f:r=Render(src,settings(),dict(j=f['j'][:1],gap=f['gap'][:1]))
    return r,Kinematics(r.room.cfg)

def one(item):
    split,r=item
    start=time.monotonic()
    folder=Z/'clips'/split
    dest=folder/'raw'/r['key']
    dest.mkdir(exist_ok=True,parents=True)
    done=dest/'index.json'
    with lock(dest/'render.lock'):
        if done.exists():
            m=read(done)
            assert m['source']==r['hash']
            return r['key'],'cached',len(m['frames'])
        p=Path(r['path'])
        if r['extension'] and not (folder/(r['key']+'.json')).exists():return r['key'],'deferred',0
        v=load(p/'frames.npz')
        assert sha(p/'frames.npz')==r['frames_sha']
        i,grasp=r['i'],r['grasp']
        assert v['tick'][i]==r['tick']
        states=read(p/'states.json')
        choose='S0' if grasp==1 else 'S1'
        scan=int(np.searchsorted(v['tick'],states[choose]['tick']))
        data={}
        times=sorted(set([scan,i-(2 if grasp==1 else 1),i]))
        for j in times:
            data[int(v['tick'][j])]=[v[k][j] for k in ('q','j','gap','tip')]
        if r['extension']:
            block=folder/(r['key']+'.npz')
            assert read(block.with_suffix('.json'))['sha']==sha(block)
            post=load(block)
            i0=2
        else:
            post=v
            i0=i
        assert digest(*(post[k][i0] for k in ('q','j','gap','v','tip','ids')))==r['hash']
        engine,kin=renderer()
        plan=lift_commands(engine.room.cfg,ccmd(v,i),grasp,COUNT)
        np.testing.assert_allclose(np.array([c.j for c in plan]),post['j'][i0+1:i0+1+COUNT],rtol=0,atol=2.e-9)
        for j in range(1,COUNT+1):
            assert int(post['tick'][i0+j])==r['tick']+5*j
            data[r['tick']+5*j]=[post[k][i0+j] for k in ('q','j','gap','tip')]
        a=RGBD/'rig-v2/control'/r['episode']
        if r['prefix']=='M7':
            ref=load(a/'calibration/poses.npz')
            readers={k:DepthReader(a/'observations'/(k+'.zst')) for k in (TD,HD)}
        ticks=sorted(data)
        q,joint,gaps,tips=[np.array([data[t][i] for t in ticks]) for i in range(4)]
        from optics7 import cameras
        c=cameras(engine.config,engine.room.cfg,joint,gaps)
        engine.rig.t=forward(kin,joint,gaps)
        for k,lens in engine.eyes.items():lens.extr=np.ascontiguousarray(c[k+'_T_optical_bed'][:,:3],dtype='f')
        frames=[]
        for j,t in enumerate(ticks):
            obs={k:x[0] for k,x in engine.frame(j,t,q[j]).items()}
            use_old=bool(r['prefix']=='M7' and t<=v['tick'][-1])
            if use_old:
                pos=(t-1440)//5
                assert ref['tick'][pos]==t
                for k in CHANNELS:
                    np.testing.assert_allclose(ref[k+'_T_bed_optical'][pos],c[k+'_T_bed_optical'][j],rtol=0,atol=1e-12)
                if t in (r['tick'],ticks[-1]):
                    for k,reader in readers.items():np.testing.assert_array_equal(obs[k],reader.at(pos))
            pic=dest/f'{t}.zst'
            write_images(pic,obs)
            frames.append(dict(tick=t,from_archive=use_old,bytes=pic.stat().st_size,sha=sha(pic),
                                images={k:array_sha(x) for k,x in obs.items()}))
        np.savez(dest/'pose.npz',tick=ticks,j=joint,gap=gaps,tip=tips,**c)
        np.savez(dest/'targets.npz',q=q)
        dump(done,dict(frames=frames,source=r['hash'],pose=sha(dest/'pose.npz'),truth=sha(dest/'targets.npz'),
            provenance='Independent M7 rerender of the saved trajectory and any verified prefix extension',
            commands=COUNT,seconds=time.monotonic()-start))
        return r['key'],'ready',len(frames)
def items(split):
    out=Z/'clips'/split
    data=catalogue(split)
    for r in data:
        if not r['extension'] or (out/(r['key']+'.json')).exists():yield split,r
def main():
    p=argparse.ArgumentParser()
    p.add_argument('split',nargs='+',choices=['train','validation','history'])
    p.add_argument('-j',type=int,default=4)
    p.add_argument('--ready',action='store_true')
    a=p.parse_args()
    with ProcessPoolExecutor(a.j) as pool:
        for split in a.split:
            data=list(items(split))
            pending=len(catalogue(split))-len(data)
            print(split,len(data),'available;',pending,'waiting for physics')
            if pending and not a.ready:raise RuntimeError('incomplete diagnostic prefix')
            for x in pool.map(one,data,chunksize=1):print(split,*x,flush=True)
if __name__=='__main__':main()
