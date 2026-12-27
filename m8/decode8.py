"""Strict ordered ffmpeg decode. Cache resized RGB8 only, never embeddings."""
import argparse, subprocess, hashlib, shutil, time
from concurrent.futures import ThreadPoolExecutor
from common8 import *
from input8 import image392, SIZE
from streams7 import rawreader
import cv2
cv2.setNumThreads(1)

def ordered(path,n):
    a=np.empty((1080,1920,3),np.uint8)
    with subprocess.Popen(rawreader(path),stdout=subprocess.PIPE) as proc:
        try:
            for i in range(n):
                if proc.stdout.readinto(a)!=a.nbytes:raise IOError((path,i))
                yield i,a
            assert not proc.stdout.read(1) and proc.wait()==0
        finally:
            if proc.poll() is None:proc.kill()

def decode_one(r,cache,cal,examples):
    file=camdir(r['episode'])/('observations/'+TOP+'.mp4')
    assert sha(file)==r['stream']
    h=hashlib.sha256()
    ix=r['start']
    for i,im in ordered(file,r['n']):
        a=image392(im,cal)
        cache[ix+i]=a
        h.update(a)
        if (r['episode'],i) in examples:
            np.save(C/f'full-{ix+i}.npy',im)
    return dict(idx=r['idx'],episode=r['episode'],pool=r['pool'],frames=i+1,
                movie_sha=r['stream'],rgb_sha=h.hexdigest())

def samples(rr):
    tr00=rr[0]
    assert tr00['episode']=='teacher/tr00'
    ex=[(tr00['episode'],(t-1440)//5) for t in (1440,1815,1970,2130,2480,2775,3720,4175,4355,4580,4735,5230)]
    for name in ('teacher/tr10','teacher/extra00','imitation/round1/tr07','teacher/va01'):
        r=next(r for r in rr if r['episode']==name)
        ex.extend((name,i) for i in sorted(set([r['n']//2,r['n']-1])))
    return ex

def run(which,workers):
    rr=read(R/'episodes.json')
    meta=read(A/'data.json')
    cal=read(R/'calibration.json')
    if which=='comparison' and not (A/'freeze.json').is_file():
        raise RuntimeError('Freeze the estimator before decoding formal clips')
    pools={'demo':[],'fit':['train','validation'],'comparison':['comparison']}[which]
    ex=samples(rr)
    sel=[r for r in rr if (r['episode'] in {k for k,i in ex} if which=='demo' else r['pool'] in pools)]
    C.mkdir(parents=True,exist_ok=True)
    path=C/'cache.json'
    fname=C/'rgb.npy'
    if path.exists():
        m=read(path)
        assert m['roi']==sha(R/'calibration.json') and m['data']==sha(R/'dataset.npz')
        cache=np.load(fname,mmap_mode='r+')
    else:
        shape=(meta['n'],SIZE,SIZE,3)
        if not fname.exists() and shutil.disk_usage(C).free<np.prod(shape)+2**29:raise OSError('Need 41 GiB for RGB8, select C8 on another volume.')
        cache=np.lib.format.open_memmap(fname,'w+',dtype='u1',shape=shape)
        m=dict(roi=sha(R/'calibration.json'),data=sha(R/'dataset.npz'),ready=[])
    m['ready']=[v for v in m['ready'] if v not in pools]
    dump(path,m)
    start=time.time()
    records=[]
    with ThreadPoolExecutor(workers) as pool:
        for i,x in enumerate(pool.map(lambda r:decode_one(r,cache,cal,ex),sel)):
            records.append(x)
            if i%10==0:print(i,x['episode'],round(time.time()-start,1),flush=True)
    cache.flush()
    grouped={}
    for k in records:
        assert k['rgb_sha']==grouped.setdefault(k['movie_sha'],k['rgb_sha'])
    table(A/f'decode_{which}.csv',records)
    m['ready']+=pools
    m[which]=dict(episodes=len(sel),seconds=time.time()-start,frames=sum(r['n'] for r in sel),streams=len(grouped))
    dump(path,m)
    print('DECODE_OK',m[which],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('which',choices=['fit','demo','comparison'])
    p.add_argument('--workers',type=int,default=7)
    a=p.parse_args()
    run(a.which,a.workers)
