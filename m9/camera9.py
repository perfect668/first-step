"""Sensor implementation in the executing process. No state is returned with RGB."""
from time import perf_counter
import numpy as np
from common9 import TOP,FILES,Z,read,array_sha
from optics7 import Render,settings
from motion import Kinematics
from audit import forward

class Live:
    def __init__(self,path,j,gap):
        cfg=settings()
        m=dict(j=j[None],gap=np.array([gap]))
        self.r=Render(path,cfg,m)
        self.kin=Kinematics(self.r.room.cfg)
        cal=read(FILES['calibration'])
        assert cfg['version']==cal['version']=='rig-v2'
        assert cfg['devices']['kinect_top']['mount']['parent']=='bed'
        assert cal['unit']=='m' and cal['roi']==[420,0,1080]
        np.testing.assert_array_equal(cal['K'],self.r.cal[TOP+'_K'])
        np.testing.assert_array_equal(cal['T_bed_optical'],self.r.cal[TOP+'_T_bed_optical'][0])
        assert array_sha(np.ascontiguousarray(self.r.room.faces,'<i4'))==read(Z/'eye.json')['faces_sha']
        self.samples=[]

    def expose(self,tick,q,j,gap):
        start=perf_counter()
        # Only the bed-mounted RGB lens is active here. Recompute the exact
        # M7 robot geometry from this pose. No animation, interpolation or file.
        self.r.rig.t=forward(self.kin,j[None],np.array([gap]))
        rgb=self.r.frame(0,tick,q,[TOP])[TOP][0]
        elapsed=(perf_counter()-start)*1000
        assert rgb.shape==(1080,1920,3) and rgb.dtype==np.uint8
        self.samples.append(dict(tick=tick,render_ms=elapsed,rgb=array_sha(rgb)))
        return rgb
