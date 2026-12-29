"""Read-only, synchronized diagnostic clips. Scoring labels never join the packet."""
import os,time,sys
from pathlib import Path
from common9 import Z,sha,read,load,dump,digest
from clips93 import read_images
from rig93 import packet,array_sha,TR
from queue9 import lock
from eye9 import predict
import numpy as np
def catalog(split):
    if split=='history':assert (Z/'freeze.json').is_file()
    return read(Z/'clips'/split/'catalogue.json')
class Clip:
    def __init__(self,split,r):
        self.path=Z/'clips'/split/'raw'/r['key']
        self.index=read(self.path/'index.json')
        self.p=load(self.path/'pose.npz')
        self.t=self.p['tick']
        assert self.t[2]==r['tick'] and (np.diff(self.t[2:])==5).all()
        assert self.index['source']==r['hash']
        assert sha(self.path/'pose.npz')==self.index['pose']
        self.cache={}
    def sample(self,i):
        if i not in self.cache:
            t=self.t[i]
            item=self.index['frames'][i]
            f=self.path/(str(t)+'.zst')
            assert t==item['tick'] and sha(f)==item['sha']
            images=read_images(f)
            assert {k:array_sha(x) for k,x in images.items()}==item['images']
            self.cache[i]=packet(t,images,self.p,i)
        return self.cache[i]
    def prior(self,build=False):
        path=self.path/'q0.npz'
        with lock(self.path/'prior.lock'):
            if not path.exists():
                assert build
                idx=[0,1,2,6,10,12,14]
                pred=[predict(self.sample(i)['views'][TR]['raw']) for i in idx]
                tmp=path.with_name('q0.part.npz')
                np.savez(tmp,index=idx,q0=np.stack([x[0] for x in pred]),crop=[x[2] for x in pred],
                      rgb=[self.index['frames'][i]['images'][TR] for i in idx])
                tmp.replace(path)
        d=load(path)
        assert all(d['rgb'][j]==self.index['frames'][i]['images'][TR] for j,i in enumerate(d['index']))
        return dict(zip(d['index'],d['q0']))
    def dense(self,build=False):
        q=self.prior(build)
        path=self.path/'q0_extra.npz'
        with lock(self.path/'extra.lock'):
            if not path.exists():
                assert build
                idx=[i for i in range(len(self.t)) if i not in q]
                pred=[predict(self.sample(i)['views'][TR]['raw']) for i in idx]
                tmp=path.with_name('q0extra.part.npz')
                np.savez(tmp,index=idx,q0=np.stack([x[0] for x in pred]),crop=[x[2] for x in pred],
                     rgb=[self.index['frames'][i]['images'][TR] for i in idx])
                tmp.replace(path)
        v=load(path)
        assert all(v['rgb'][j]==self.index['frames'][i]['images'][TR] for j,i in enumerate(v['index']))
        q.update(dict(zip(v['index'],v['q0'])))
        assert set(q)==set(range(len(self.t)))
        return q

def prep(split,watch=False,dense=False):
    root=Z/'clips'/split
    while watch and not (root/'catalogue.json').is_file():time.sleep(10)
    rows=catalog(split)
    start=time.monotonic()
    while True:
        n=0
        for r in rows:
            p=root/'raw'/r['key']
            if not (p/'index.json').is_file():continue
            if not (p/('q0_extra.npz' if dense else 'q0.npz')).is_file():
                c=Clip(split,r)
                q=c.dense(True) if dense else c.prior(True)
                print(split,r['key'],digest(q[2])[:10],flush=True)
            n+=1
        print(split,n,'of',len(rows),int(time.monotonic()-start),flush=True)
        if n==len(rows) or not watch:break
        if time.monotonic()-start>3600:raise TimeoutError
        time.sleep(14)
if __name__=='__main__':
    for split in sys.argv[1:]:
        if not split.startswith('--'):prep(split,'--wait' in sys.argv,'--dense' in sys.argv)
