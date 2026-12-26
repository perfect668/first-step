"""M7-only visual materials, applied after M5 builds its unchanged CAD geometry."""
from common7 import HERE,read
from shots import Rig as M5Rig
import numpy as np


def category(name):
    if name.startswith(('AR5-5_07L_', 'AR5-5_07R_')):
        return 'arm'
    if name in ('R_adapter','L_adapter'):
        return 'adapter'
    if name.startswith(('R_gripper_', 'L_gripper_')):
        return 'gripper'
    return None


class Rig(M5Rig):
    def __init__(self,room,j,gaps,finish=None):
        super().__init__(room,j,gaps)
        if finish is None:
            finish = read(HERE/'config/cameras.json')['render']['h1_finish']
        self.finish = finish
        self.colors = {}
        groups = {'arm':0,'adapter':0,'gripper':0}
        for name,_,(v,_) in self.links:
            field = category(name)
            if field is None:
                continue
            rgb = np.asarray(finish[field],np.float32)
            assert rgb.shape==(3,) and ((rgb>=0)&(rgb<=255)).all()
            # M4 vertex layout is XYZ | normal | UV | RGB | surface mode.
            # Changing albedo here cannot change positions, faces or joints.
            v[:,8:11] = rgb
            assert (v[:,8:11]==rgb).all()
            self.colors[name] = rgb.tolist()
            groups[field] += 1
        assert groups=={'arm':16,'adapter':4,'gripper':6},groups
