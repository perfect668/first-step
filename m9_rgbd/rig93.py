"""Acquisition on the execution side. Optics and poses are from the physical tick."""
from time import perf_counter
from pathlib import Path
import numpy as np
from audit import forward
from common9 import array_sha, FILES, read
from geometry7 import pose,intrinsics
from motion import Kinematics
from optics7 import Render,settings

TOP='kinect_top'
HEAD='orbbec_head'
TR,TD,HR,HD=CHANNELS=('kinect_top_rgb','kinect_top_depth','orbbec_head_rgb','orbbec_head_depth')
SIZE={TR:(1080,1920,3),TD:(424,512),HR:(720,1280,3),HD:(800,1280)}
SCHEMA='h1.rgbd/1'
ALLOWED={'V0':(TR,), 'VT':(TR,TD), 'VH':(TR,HR,HD),'VB':CHANNELS}

def packet(t,images,cal,index,mode='VB'):
    """Copy out only image bytes, validity, calibrated transforms and clock."""
    keys=ALLOWED[mode]
    return dict(schema=SCHEMA,tick=int(t),exposure_s=int(t)/120.,mode=mode,
        views={k:dict(K=cal[k+'_K'].copy(),T=cal[k+'_T_bed_optical'][index].copy(),
                raw=images[k].copy(),valid=(images[k]!=0 if k.endswith('depth') else None),
                scale=.001 if k.endswith('depth') else None) for k in keys})

def validate(sample,mode,tick):
    assert set(sample)=={'schema','tick','exposure_s','mode','views'}
    assert sample['schema']==SCHEMA and sample['mode']==mode and sample['tick']==tick
    assert sample['exposure_s']==tick/120. and set(sample['views'])==set(ALLOWED[mode])
    for k,v in sample['views'].items():
        assert set(v)=={'K','T','raw','valid','scale'}
        x=v['raw']
        assert x.shape==SIZE[k] and x.flags.c_contiguous and v['K'].shape==(3,3) and v['T'].shape==(4,4)
        if k in (TD,HD):
            assert x.dtype==np.uint16 and v['scale']==.001 and np.array_equal(v['valid'],x!=0)
        else:assert x.dtype==np.uint8 and v['valid'] is v['scale'] is None

def restrict(p,mode):
    return dict(p,mode=mode,views={k:p['views'][k] for k in ALLOWED[mode]})

class Live:
    def __init__(self,path,j,gap,mode='VB'):
        self.mode=mode
        cfg=self.cfg=settings()
        assert cfg['version']=='rig-v2'
        self.r=r=Render(path,cfg,dict(j=j[None],gap=np.array([gap])))
        self.kin=Kinematics(r.room.cfg)
        self.samples=[]
        self.last=-1
        self.bed=cfg['devices'][TOP]
        head=cfg['devices'][HEAD]
        self.mount=pose(head['mount']['T_parent_rgb'])
        self.stereo=pose(head['stereo']['T_rgb_depth'])
        assert self.bed['mount']['parent']=='bed' and head['mount']['parent']=='Head_link'
        for name,lens in r.eyes.items():
            op=lens.op
            assert not any(op['distortion']['coefficients'])
            assert (lens.cache is not None)==name.startswith(TOP)
            assert (op['height'],op['width'])==SIZE[name][:2]
            if lens.depth:assert op['invalid']==0 and op['unit_m']==.001
        for k in (TR,TD):
            assert np.array_equal(r.eyes[k].extr[0],r.cal[k+'_T_optical_bed'][0,:3].astype('f'))
        ref=read(FILES['calibration'])
        assert ref['roi']==[420,0,1080] and ref['unit']=='m'
        np.testing.assert_array_equal(ref['K'],r.cal[TR+'_K'])
        np.testing.assert_array_equal(ref['T_bed_optical'],r.cal[TR+'_T_bed_optical'][0])

    def update(self,j,gap):
        r=self.r
        r.rig.t=links=forward(self.kin,j[None],np.array([gap]))
        base,head=links['base_link'],links['Head_link']
        joint=np.linalg.inv(base)@head
        c=r.cal
        c['T_bed_base']=base
        c['T_bed_Head_link']=c[HEAD+'_T_bed_mount']=head
        c['T_base_Head_link']=joint
        rgb=(base@joint)@self.mount
        for k,T in ((HR,rgb),(HD,rgb@self.stereo)):
            c[k+'_T_bed_optical']=T
            c[k+'_T_optical_bed']=inv=np.linalg.inv(T)
            # M7 Lens copied float32 on construction. Mutate the actual rasterizer input.
            r.eyes[k].extr[0]=inv[0,:3]

    def expose(self,tick,q,j,gap):
        assert tick>self.last
        self.last=tick
        start=perf_counter()
        self.update(j,gap)
        # No triangle ID or other renderer side channel reaches the controller.
        images={k:val[0] for k,val in self.r.frame(0,tick,q).items()}
        end=perf_counter()
        self.last_images=images  # execution-side keyframe archive, never an extra exposure
        p=packet(tick,images,self.r.cal,0,self.mode)
        key=perf_counter()
        row=dict(tick=int(tick),render_ms=(end-start)*1e3,pack_ms=(key-end)*1e3,
            images={k:array_sha(x) for k,x in images.items()},
            T={k:self.r.cal[k+'_T_bed_optical'][0].copy() for k in CHANNELS})
        row['audit_ms']=(perf_counter()-key)*1e3
        self.samples.append(row)
        return p
