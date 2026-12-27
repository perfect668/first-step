"""CPU-only post-render of the executed clocks. Never a source for control.

At 24 Hz store all four rig-v2 streams. H.264 and lossless optical Z use
the original M7 writers & decoder checks. Reuse an encoding only when every
input byte (including absolute ticks) of a block is identical.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from time import time,sleep
import argparse,os,shutil,traceback
import numpy as np
from common9 import *
from queue9 import atomic,lock,HALT
from optics7 import Render,settings,CONFIG
from timeline7 import schedule,timeline
from streams7 import DepthWriter,RGBWriter,ffmpeg
import subprocess

CAM=Z/'cameras'
CHUNK=96
SOURCE=['camera7.py','optics7.py','appearance7.py','project7.cc','streams7.py']
VERSION=digest(*(sha(M/p) for p in SOURCE),sha(CONFIG))
VARS=('tick','j','gap','q')

def block_id(a,b,view,scene):
    return digest(VERSION,scene,*(view[k][a:b] for k in VARS))

def blocks(p):
    with np.load(p/'frames.npz') as data:view={k:data[k] for k in VARS}
    n=len(view['tick'])
    cfg=read(p/'config.json')
    # Exclude no geometric detail. The static room, transform and topology
    # must also match when sharing diagnostic video bytes.
    scene=digest(sha(p/'config.json'),sha(p/'mesh.npz'))
    return [dict(first=a,last=min(n,a+CHUNK)-1,
                 id=block_id(a,min(n,a+CHUNK),view,scene),scene=scene)
            for a in range(0,n,CHUNK)]

def package(job):
    p,rec=job
    key=rec['id']
    dest=CAM/'blocks'/key
    with lock(CAM/'locks'/key):
        if (dest/'proof.json').is_file():return key
        started=time()
        cfg=settings()
        a=rec['first'];b=rec['last']+1
        with np.load(p/'frames.npz') as d:state={k:d[k][a:b] for k in VARS}
        assert block_id(0,b-a,state,rec['scene'])==key
        folder=CAM/'pending'/(key+'.'+str(os.getpid())+'-'+str(time()))
        folder.mkdir(parents=True)
        r=Render(p,cfg,state)
        np.savez_compressed(folder/'poses.npz',tick=state['tick'],**r.cal)
        writers={}
        for dev,device in cfg['devices'].items():
            if not device['enabled']:continue
            for channel in ('rgb','depth'):
                op=device[channel]
                name=dev+'_'+channel
                writer,suffix=(RGBWriter,'.mp4') if channel=='rgb' else (DepthWriter,'.zst')
                writers[name]=writer(folder/(name+suffix),(op['height'],op['width']),24,cfg['render'])
        assert len(writers)==4
        raw=[]
        for i,tick in enumerate(state['tick']):
            data=r.frame(i,int(tick),state['q'][i])
            raw.append(array_sha(data[TOP][0]))
            for k,(im,_) in data.items():writers[k].write(im)
        proofs={k:w.finish() for k,w in writers.items()}
        assert all(s['decoded']==s['frames']==b-a for s in proofs.values())
        files={f.name:sha(f) for f in sorted(folder.iterdir())}
        dump(folder/'proof.json',dict(version=VERSION,id=key,started=started,seconds=time()-started,
            first=int(state['tick'][0]),last=int(state['tick'][-1]),source=str(p.relative_to(Z)),
            ticks=state['tick'],top=raw,streams=proofs,files=files))
        dest.parent.mkdir(parents=True,exist_ok=True)
        assert not dest.exists()
        folder.rename(dest)
    return key

def index(p,parts):
    path=CAM/p.relative_to(Z)
    dest=path/'capture.json'
    if dest.is_file():return read(dest)
    now=utc()
    cfg=settings()
    info=read(p/'record.json')
    assert info['frames_sha256']==sha(p/'frames.npz')
    h={}
    for rec in parts:
        proof=read(CAM/'blocks'/rec['id']/'proof.json')
        assert proof['version']==VERSION and len(proof['ticks'])==rec['last']-rec['first']+1
        h.update(zip(proof['ticks'],proof['top']))
    streams,t,u=schedule(cfg,'control',info['first'],info['last'])
    np.testing.assert_array_equal(t,list(h))
    live=read(p/'acquire.json')['render']
    for r in live:assert r['rgb']==h[r['tick']],(p,r['tick'])
    path.mkdir(parents=True,exist_ok=True)
    report=timeline(path,streams,t,u,cfg['clock_hz'])
    for channel in ('kinect_top_rgb','orbbec_head_rgb'):
        (path/(channel+'.ffconcat')).write_text('ffconcat version 1.0\n'+''.join(
            "file '"+os.path.relpath(CAM/'blocks'/b['id']/(channel+'.mp4'),path)+"'\n" for b in parts))
    meta=dict(time=now,episode=str(p.relative_to(Z)),version=VERSION,clocks=report,blocks=parts,
         live_verified=len(live),source=info['frames_sha256'],frames=len(t),first=int(t[0]),last=int(t[-1]),
         role='post-rendered execution, RGB8 same-tick match at every online sensor request')
    dump(dest,meta)
    print('INDEX',p.relative_to(Z),len(t),len(live),flush=True)
    return meta

def init_worker():
    os.nice(8)

def loop(workers,examples=None):
    mutex=lock(CAM/'writer.lock')
    dump(CAM/'rig.json',settings())
    ng=len(examples) if examples else 160
    pending={}
    todo={}
    waiting={}
    rejected=set()
    completed={}
    next_update=next_scan=0.
    start=time()
    def refresh():
        progress=dict(utc=utc(),episodes=len(completed),waiting=len(waiting),running=len(pending),
                 queue=len(todo),frames=sum(x['frames'] for x in completed.values()),
                 rgb_verified=sum(x['live_verified'] for x in completed.values()),errors=sorted(rejected))
        atomic(Z/'camera_progress.json',progress)
        print('ACQUISITION',progress,flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=init_worker) as pool:
        while time()<HALT-15:
            if time()>=next_scan:
                ready=examples or [Z/test/id/g for test in TESTS for id in KEYS for g in 'CDAB']
                for p in ready:
                    if p in completed or p in waiting or not (p/'complete.json').exists():continue
                    dest=CAM/p.relative_to(Z)/'capture.json'
                    if dest.exists():
                        completed[p]=read(dest)
                        continue
                    parts=blocks(p)
                    waiting[p]=parts
                    for rec in parts:
                        key=rec['id']
                        if key in pending or key in todo or (CAM/'blocks'/key/'proof.json').is_file():continue
                        todo[key]=(p,rec)
                next_scan=time()+8
            for k,f in list(pending.items()):
                if not f.done():continue
                try:assert f.result()==k
                except Exception:
                    traceback.print_exc()
                    rejected.add(k)
                del pending[k]
            for p,parts in list(waiting.items()):
                if all((CAM/'blocks'/r['id']/'proof.json').is_file() for r in parts):
                    completed[p]=index(p,parts)
                    del waiting[p]
                    next_update=0
            if time()>=next_update:
                refresh()
                next_update=time()+120
            if len(completed)==ng:break
            if time()>=HALT-240 or (CAM/'drain').is_file():break
            if shutil.disk_usage(CAM).free>4*2**30:
                while todo and len(pending)<workers:
                    k=next(iter(todo))
                    pending[k]=pool.submit(package,todo.pop(k))
            if rejected and not pending and not todo:raise RuntimeError(rejected)
            sleep(1.5 if (todo or pending) else 6.)
    refresh()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=7)
    ap.add_argument('--test',nargs='+')
    a=ap.parse_args()
    loop(a.workers,[Z/e for e in a.test] if a.test else None)
