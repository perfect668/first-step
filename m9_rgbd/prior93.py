"""Frozen M8, ordered 1080p RGB -> single-image q0. Stream directly from M7."""
from pathlib import Path
import hashlib, argparse, time, os
import numpy as np
from common9 import R,FILES, RGBD, Z,read,rows,sha,hashes,table
from queue9 import lock,atomic

def build(pool):
    if pool=='comparison':assert (Z/'freeze.json').is_file()
    from infer8 import Estimator,image392
    from decode8 import ordered
    import torch
    torch.set_num_threads(1)
    proof=hashes()
    dest=Z/'prior'/pool
    dest.mkdir(parents=True,exist_ok=True)
    specs=[r for r in read(R/'episodes.json') if r['pool']==pool]
    ref={int(x['idx']):x for x in rows(R/'evidence'/('decode_comparison.csv' if pool=='comparison' else 'decode_fit.csv'))}
    baseline=np.load(R/pool/'prediction.npy','r') if pool!='train' else None
    est=Estimator(FILES['weights'],FILES['dino'],FILES['calibration'],'cuda')
    assert est.amp and est.epoch==34 and est.cal['version']=='rig-v2'
    start=time.time()
    summary=[]
    for r in specs:
        key=dest/f"{r['idx']:03d}"
        with lock(key.with_suffix('.lock')):
            receipt=key.with_suffix('.json')
            target=key.with_suffix('.npy')
            if receipt.exists():
                result=read(receipt)
                assert result['prior']==sha(target) and result['proof']==proof and result['stream']==r['stream']
            else:
                path=RGBD/'rig-v2/control'/r['episode']/'observations/kinect_top_rgb.mp4'
                assert sha(path)==r['stream']
                q0=np.empty((r['n'],1891,3),'f4')
                h=hashlib.sha256()
                before=time.time()
                for i,img in ordered(path,r['n']):
                    h.update(image392(img,est.cal))
                    q0[i],_=est.predict(img)
                dur=time.time()-before
                assert np.isfinite(q0).all() and h.hexdigest()==ref[r['idx']]['rgb_sha']
                tmp=key.with_suffix('.part.npy')
                np.save(tmp,q0)
                tmp.replace(target)
                diff=None
                if baseline is not None:
                    a=r['start']-specs[0]['start']
                    diff=float(np.abs(baseline[a:a+len(q0)]-q0).max())*1000
                    assert diff<0.002,(r['episode'],diff)
                result=dict(idx=r['idx'],episode=r['episode'],pool=pool,n=len(q0),proof=proof,
                    seconds=dur,stream=r['stream'],crop=h.hexdigest(),prior=sha(target),m8_max_abs_mm=diff)
                atomic(receipt,result)
            summary.append({k:v for k,v in result.items() if k!='proof'})
            print(r['idx'],r['episode'],r['n'],round(result['seconds'],3),result['m8_max_abs_mm'],round(time.time()-start),flush=True)
    table(Z/('prior_'+pool+'.csv'),summary)
    print('COMPLETE',pool,sum(r['n'] for r in summary),torch.cuda.max_memory_allocated(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pool',nargs='+',choices=['train','validation','comparison'])
    for name in p.parse_args().pool:build(name)
