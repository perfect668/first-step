"""Single-input latency with different decoded RGB frames, separated from video I/O."""
from time import perf_counter
import argparse,cv2,torch
from infer8 import Estimator
from common8 import *
from decode8 import ordered

def measure(weights,trace,dest):
    torch.set_num_threads(4)
    rr=read(R/'episodes.json')[0]
    assert rr['episode']=='teacher/tr00' and rr['n']==759
    assert sha(weights)==read(trace/'inference.json')['training_sha']
    assert read(trace/'inference.json')['batch']==1
    p=Estimator(weights,DINO,R/'calibration.json','cuda')
    ref=np.load(trace/'prediction.npy',mmap_mode='r')
    example=np.rint(np.linspace(0,rr['n']-1,120)).astype(int)
    selected=set(example)
    video=camdir(rr['episode'])/'observations/kinect_top_rgb.mp4'
    cases=[im.copy() for i,im in ordered(video,rr['n']) if i in selected]
    assert len(cases)==len(example)==120
    for j in range(15):p.predict(cases[j])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    result=[]
    for i,frame in zip(example,cases):
        start=perf_counter()
        vertices,cam=p.predict(frame)
        dt=(perf_counter()-start)*1.e3
        np.testing.assert_array_equal(vertices,ref[i])
        result.append(dict(tick=1440+5*i,frame=i,ms=dt))
    ms=np.array([v['ms'] for v in result])
    record=dict(episode=rr['episode'],n=len(example),warmup=15,batch=1,weights=sha(weights),
         kind='decoded 1920x1080 RGB8 to CPU vertex arrays; excludes file IO and overlays',
         device=torch.cuda.get_device_name(),gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20,
         amp=p.amp,torch=str(torch.__version__),cv=cv2.__version__,identical=len(result),
         median_ms=float(np.median(ms)),p95_ms=float(np.quantile(ms,.95)),mean_ms=float(ms.mean()),
         min_ms=float(ms.min()),max_ms=float(ms.max()))
    dest.mkdir(exist_ok=True,parents=True)
    table(dest/'latency.csv',result)
    dump(dest/'latency.json',record)
    print('LATENCY_OK',len(result),record['median_ms'],record['p95_ms'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,default=R/'weights/visual.pt')
    p.add_argument('--trace',type=Path,default=R/'demo')
    p.add_argument('--out',type=Path,default=A)
    a=p.parse_args()
    measure(a.weights,a.trace,a.out)
