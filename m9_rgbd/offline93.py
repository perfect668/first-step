"""Four synchronized offline estimators. No truth/visibility/closure labels.
Store lossless per-frame q0, q_fused and q_used. No simulated pin in this pass.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import ExitStack
import argparse,sys,os,time,hashlib,subprocess,shutil
from functools import lru_cache
import numpy as np
from common9 import Z,R,N,RGBD,sha,digest,read,rows,nominal,dump
from queue9 import atomic,lock
from rig93 import TR,TD,HR,HD,SIZE,CHANNELS,packet
from streams7 import rawreader,DepthReader,zpack,zunpack
from condition9 import condition
from cloth import Grip
from motion import OPEN
from fuse93 import all_modes,SETTINGS
D=Path(__file__).resolve().parent
MODES=('V0','VT','VH','VB')
# 3 q_fused XOR q0 blocks, then 4 q_used XOR corresponding q_fused blocks
BLOCK=16

@lru_cache(1)
def signature():
    src=[D/x for x in ('rig93.py','fuse93.py','surface93.cc','constraints93.py','guard93.cc',
                       'config.json','offline93.py')]+[N/'condition9.py',N/'separate9.cc']
    libs=[Z/'lib'/(x+'.so') for x in ('surface93','guard93','separate9')]
    return {p.name:sha(p) for p in src+libs}

def key(r):
    return f"{r['idx']:03d}"
def prior(r):
    root=Z/'prior'/r['pool']/key(r)
    proof=read(root.with_suffix('.json'))
    assert proof['idx']==r['idx'] and proof['stream']==r['stream'] and proof['n']==r['n']
    f=root.with_suffix('.npy')
    assert sha(f)==proof['prior']
    return np.load(f,'r'),proof['prior']

def synchronized(r):
    folder=RGBD/'rig-v2/control'/r['episode']
    inv=rows(Z/'inventory.csv')[r['idx']]
    assert r['episode']==inv['episode'] and sha(folder/'capture_complete.json')==inv['receipt']
    m=read(folder/'capture_complete.json')
    for name,h in m['files'].items():
        if name.startswith('observations/') or name=='calibration/poses.npz':
            assert sha(folder/name)==h
    poses=folder/'calibration/poses.npz'
    obs=folder/'observations'
    with np.load(poses,allow_pickle=False) as p:
        cal={k:p[k] for k in p.files if k.endswith(('_T_bed_optical','_K'))}
        ticks=p['tick']
    np.testing.assert_array_equal(ticks,np.arange(r['first'],r['last']+1,5))
    n=r['n']
    assert len(ticks)==n
    rgb={k:np.empty(SIZE[k],dtype='u1') for k in (TR,HR)}
    depth={k:DepthReader(obs/(k+'.zst')) for k in (TD,HD)}
    hashes={k:hashlib.sha256() for k in depth}
    with ExitStack() as files:
        pipes={k:files.enter_context(subprocess.Popen(rawreader(obs/(k+'.mp4')),stdout=subprocess.PIPE)) for k in rgb}
        try:
            for i,t in enumerate(ticks):
                images={}
                for k,a in rgb.items():
                    if pipes[k].stdout.readinto(a)!=a.nbytes:raise IOError((r['episode'],k,i))
                    images[k]=a
                for k,meter in depth.items():
                    images[k]=a=meter.at(i)
                    hashes[k].update(a)
                yield i,packet(t,images,cal,i)
            for k,proc in pipes.items():assert not proc.stdout.read(1) and proc.wait()==0
            for k,meter in depth.items():assert hashes[k].hexdigest()==meter.index['raw_sha256']
        finally:
            for proc in pipes.values():
                if proc.poll() is None:proc.kill()

@lru_cache(1)
def setup():
    return nominal()[1],Grip.empty(np.eye(4),OPEN)

def arrays(d):
    return {k:np.asarray(v) for k,v in d.items()}

def predict(q0,packet,check=False):
    m,empty=setup()
    meshes=[]
    trace=[]
    ticks=packet['tick']
    for mode,q,d,info in all_modes(q0,packet,check=check):
        assert mode==MODES[len(meshes)]
        assert not len(empty.ids)
        used,log=condition(q,empty,m)
        guard=info.get('guard',{})
        trace.append(dict(supported=(d[:,:4]>0).sum(0),conflict=int(d[:,4].sum()),contour_reject=int(d[:,5].sum()),
            fallback=info.get('fallback',False),unsupported=info.get('unsupported',0),
            crossed=log['residual_crossings'],moved=log['changed'],mean_mm=log['mean_mm'],max_mm=log['max_mm'],
            corrected=guard.get('corrected',0),cancelled=guard.get('cancelled',0),
            guarded=np.sum([x.get('guard',{}).get('conflicts',np.zeros(3,dtype=int)) for x in [*info.get('previous',[]),info]],axis=0),
            reasons=info.get('plane_reasons',np.zeros((2,8),'i4')),
            steps=info.get('n_step',np.zeros(2,'i4')),strip=info.get('n_boundary_plane',np.zeros(2,'i4'))))
        meshes.append([q,used])
    missing=np.array([1.-packet['views'][k]['valid'].mean() for k in (TD,HD)],'f')
    meta={k:np.stack([v[k] for v in trace]) for k in trace[0]}
    return np.stack(meshes),dict(tick=ticks,missing=missing,**meta)

def encode(a):
    assert a.dtype==np.float32 and a.shape[1:]==(4,2,1891,3)
    z=a.view('u4')
    delta=np.concatenate([z[:,1:,0]^z[:,0:1,0],z[:,:,0]^z[:,:,1]],axis=1)
    b=np.ascontiguousarray(np.moveaxis(delta.view('u1').reshape(-1,4),1,0))
    return bytes(zpack(b,3))

def decode(data,q0):
    n=len(q0)
    h=zunpack(data,4*n*7*1891*3)
    delta=h.reshape(4,-1).T.copy().view('u4').reshape(n,7,1891,3)
    z=np.empty((n,4,2,1891,3),'u4')
    z[:,0,0]=q0.view('u4')
    z[:,1:,0]=delta[:,:3]^z[:,0:1,0]
    z[:,:,1]=delta[:,3:]^z[:,:,0]
    return z.view('f4')

def output(r):
    return Z/'offline'/r['pool']/key(r)

def blocks(r):
    p=output(r)
    m=read(p/'complete.json')
    q0,ref=prior(r)
    assert m['signature']==signature() and m['prior']==ref and m['archive']==sha(p/'meshes.zst')
    n=0
    with (p/'meshes.zst').open('rb') as f:
        for block in m['blocks']:
            i=block['start'];j=i+block['n']
            assert i==n
            d=decode(f.read(block['bytes']),q0[i:j])
            assert digest(d)==block['out']
            yield i,d
            n=j
        assert not f.read(1) and n==r['n']

def one(r):
    p=output(r)
    if r['pool']=='comparison':assert (Z/'freeze.json').exists()
    p.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    with lock(p/'run.lock'):
        receipt=p/'complete.json'
        target=p/'meshes.zst'
        if receipt.exists():
            m=read(receipt)
            assert m['signature']==signature() and m['archive']==sha(target) and m['info']==sha(p/'diagnostic.npz')
            return (key(r),r['pool'],r['n'],'cached')
        if shutil.disk_usage(Z).free<6*2**30:raise OSError('reserve disk for execution')
        tmp=p/'meshes.part'
        q0,h=prior(r)
        assert q0.shape==(r['n'],1891,3)
        buf=[];index=[];stats=[]
        select=sorted(set([0,len(q0)//2,len(q0)-1]))
        with tmp.open('wb') as f:
            for i,sample in synchronized(r):
                q,d=predict(q0[i],sample,check=i in select)
                buf.append(q)
                stats.append(d)
                if len(buf)==BLOCK or i+1==r['n']:
                    a=np.stack(buf)
                    orig=i+1-len(buf)
                    code=encode(a)
                    chk=decode(code,q0[orig:i+1])
                    assert digest(a)==digest(chk)
                    f.write(code)
                    index.append(dict(start=orig,n=len(buf),bytes=len(code),out=digest(a)))
                    buf.clear()
        assert not buf and len(stats)==r['n']
        tmp.replace(target)
        np.savez_compressed(p/'diagnostic.npz',**{k:np.stack([a[k] for a in stats]) for k in stats[0]})
        elapsed=time.monotonic()-start
        rec=dict(idx=r['idx'],episode=r['episode'],pool=r['pool'],modes=MODES,frames=len(stats),
            signature=signature(),prior=h,blocks=index,info=sha(p/'diagnostic.npz'),verified_masks=select,
            archive=sha(target),bytes=target.stat().st_size,seconds=elapsed)
        atomic(receipt,rec)
    return key(r),r['pool'],r['n'],round(elapsed,2),round(target.stat().st_size/1e6,1)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('pools',nargs='+',choices=['train','validation','comparison'])
    a.add_argument('-j',type=int,default=5)
    a.add_argument('--only',nargs='+',type=int)
    args=a.parse_args()
    if 'comparison' in args.pools:assert (Z/'freeze.json').exists()
    records=[r for r in read(R/'episodes.json') if r['pool'] in args.pools and (not args.only or r['idx'] in args.only)]
    assert records
    # Instructions for perception are deliberately limited to index and clock.
    jobs=[{k:r[k] for k in ('idx','episode','n','pool','first','last','stream')} for r in records]
    print('OFFLINE',len(jobs),sum(r['n'] for r in jobs),'workers',args.j,flush=True)
    start=time.monotonic()
    done=0
    with ProcessPoolExecutor(args.j) as exe:
        handles=[exe.submit(one,j) for j in jobs]
        for handle in as_completed(handles):
            try:res=handle.result()
            except BaseException:
                for h in handles:h.cancel()
                raise
            done+=res[2]
            print('done',*res,'frames',done,'s',round(time.monotonic()-start),flush=True)
if __name__=='__main__':main()
