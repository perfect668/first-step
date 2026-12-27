"""Sensor-only cross-check before training. Never called from estimator."""
from common8 import *
from input8 import project, affine
from sample7 import Sample
from camera_check7 import physical_scene,hit_test,Render
from PIL import Image, ImageDraw
from time import time
import argparse, hashlib

def check(trial=False):
    from geometry7 import transform, pixels
    out=[]
    rec=read(R/'episodes.json')
    ref=read(R/'calibration.json')
    q=np.load(R/'truth.npy','r')
    ms=load(R/'dataset.npz')
    start=time()
    picks=['teacher/tr00','teacher/tr10','teacher/extra00','imitation/round1/tr07','teacher/va01']
    for r in rec:
        name=r['episode']
        if name not in picks or trial and name!=picks[0]: continue
        src=O/name
        reader=Sample(camdir(name))
        j=r['start']
        ii=[(k-1440)//5 for k in (1440,1815,1970,2130,2480,2775,3720,4175,4355,4580,4735,5230)] if name==picks[0] else sorted(set([r['n']//2,r['n']-1]))
        ticks=ms['tick'][j+np.array(ii)]
        m={k:ms[k][j+np.array(ii)] for k in ('j','gap')}
        model=Render(src,reader.cfg,m)
        for a,(i,t) in enumerate(zip(ii,ticks)):
            xyz=q[j+i]
            obs,meta=reader.at(int(t))
            assert meta['streams'][TOP]['frame']==i
            np.testing.assert_array_equal(xyz,obs['q'])
            rgb=obs[TOP]
            original=np.load(C/f'full-{j+i}.npy')
            np.testing.assert_array_equal(original,rgb)
            assert sha(R/'calibration.json')==read(C/'cache.json')['roi']
            K=obs[TOP+'_K']
            W=obs[TOP+'_T_optical_bed']
            np.testing.assert_array_equal(obs[TOP+'_T_bed_optical'],ref['T_bed_optical'])
            np.testing.assert_array_equal(K,ref['K'])
            p,z=project(xyz,K,W)
            assert np.min(z)>.1 and np.mean(p[:31,0])>np.mean(p[-31:,0])
            p392,_=project(xyz,ref['K392'],W)
            pp=(np.c_[p,np.ones(len(p))]@np.array(ref['A']).T)[:,:2]
            reproj=abs(pp-p392).max()
            assert reproj<1e-5
            scene=physical_scene(model,xyz,a)
            labs=hit_test(scene,reader.cfg,model.cal,a)
            assert (scene['site'][:1891]=='cloth').all()
            top=labs[TOP]
            np.testing.assert_allclose(top['uv'][:1891],p,atol=1e-5)
            vis=top['line_of_sight'][:1891]
            dt=labs['kinect_top_depth']
            keep=dt['surface'][:1891]
            u,v=dt['pix'][:1891][keep].T
            raw=obs['kinect_top_depth'][v,u]
            zerr=abs(raw-dt['cell_z'][:1891][keep]*1000.)
            assert len(raw)>100 and zerr.max()<.52
            reg=obs['kinect_top_depth_in_rgb_m']
            x,y=top['pix'][:1891][vis].T
            vals=np.array([reg[np.clip(y+b,0,1079),np.clip(x+c,0,1919)] for b in range(-2,3) for c in range(-2,3)])
            valid=np.isfinite(vals).any(0)
            ze=np.nanmin(abs(vals[:,valid]-z[vis][valid]),0)*1000.
            item=dict(episode=name,tick=t,row=j+i,phase=ms['phase'][j+i],rgb_match=1,q_match=1,
                      rgb_raw=hashlib.sha256(rgb).hexdigest(),q_sha=digest(xyz),transform_max_px=float(reproj),
                      visible=vis.sum(),raw_n=len(raw),raw_max_mm=zerr.max(),raw_med_mm=np.median(zerr),
                      reg_n=len(ze),reg_med_mm=np.median(ze),reg_p95_mm=np.quantile(ze,.95))
            out.append(item)
            if name==picks[0]:
                if int(t)==4175:
                    Image.fromarray(rgb).save(A/'check_4175.png')
                im=Image.fromarray(rgb)
                draw=ImageDraw.Draw(im)
                for vtx,row in enumerate(p):
                    for step in (1,31):
                        if vtx+step>=1891 or step==1 and vtx%31==30:continue
                        if vis[vtx] and vis[vtx+step]:
                            draw.line([tuple(row),tuple(p[vtx+step])],fill=(12,255,214),width=2)
                im.resize((960,540),Image.Resampling.LANCZOS).save(A/f'check_{int(t)}.jpg',quality=94)
            print(name,t,'visible',vis.sum(),'depth max mm',round(zerr.max(),4),'s',round(time()-start,1),flush=True)
    table(A/('demo.csv' if trial else 'checks.csv'),out)
    print('SENSOR_ALIGNMENT',len(out),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--trial',action='store_true')
    check(p.parse_args().trial)
