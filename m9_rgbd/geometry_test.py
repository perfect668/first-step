"""First train-only numerical check with full-size live and archival images."""
from common9 import *
from rig93 import *
from fuse93 import *
from streams7 import read_rgb, DepthReader
from condition9 import condition,crossings
from cloth import Grip
import time
def example():
    a=RGBD/'rig-v2/control/teacher/tr00'
    cal=load(a/'calibration/poses.npz')
    prior=np.load(Z/'prior/train/000.npy')
    f=load(O/'teacher/tr00/frames.npz')
    depth={k:DepthReader(a/'observations'/(k+'.zst')) for k in (TD,HD)}
    mesh=nominal()[1]
    for tick in (1440,1805,1815,1850,3720,4175):
        i=int((tick-1440)//5)
        q0=prior[i]
        gt=f['q'][i]
        tip=f['tip'][i if tick in [1815,4175] else (1815-1440)//5 if tick<3500 else (4175-1440)//5]
        u=[1395,1426] if tick<3500 else [1865,1866]
        g=Grip.empty(tip,float(f['gap'][i]))
        now=load(Z/'qa'/str(tick)/'images.npz')
        for what in ['live','arch']:
            images=now.copy()
            if what=='arch':
                for k in (TR,HR):images[k]=read_rgb(a/'observations'/(k+'.mp4'),24,i,SIZE[k][:2])
            for k in depth:np.testing.assert_array_equal(depth[k].at(i),images[k])
            p=packet(tick,images,cal,i)
            start=time.perf_counter()
            data=list(all_modes(q0,p,check=tick==1815 and what=='live'))
            print(tick,what,'fusion all modes %.1f ms'%((time.perf_counter()-start)*1e3))
            for mode,q,diag,meta in data:
                a1=time.perf_counter()
                used,info=condition(q,g,mesh)
                elapsed=(time.perf_counter()-a1)*1000
                m=(q-gt)*1000
                err=m[u]@tip[:3,:3]
                near=np.linalg.norm(m[::31],axis=1).mean()
                dev=np.linalg.norm(m,axis=1).mean()
                rz=np.linalg.norm((used-q)[u],axis=1).mean()*1000
                print(mode,'avg %.2f near %.2f, tcp %.2f %.2f %.2f diff %.2f %.2f cond %.2f %.1fms'%(dev,near,*err.mean(0),*(err[1]-err[0])[1:],rz,elapsed))
                if tick==1805 and mode=='VB':print('supports',diag[1395].round(3),meta)
            if tick==1805 and what=='live':
                xyz,m=features(q0,p)
                for j in range(2):
                    for k in range(43,48):
                        d=m[2][j,k]
                        print(j,k,m[1][j,k].round(2),d[d[:,5]>0,3].round(2))
if __name__=='__main__':example()
