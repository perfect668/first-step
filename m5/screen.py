"""Rigid approach clearance on the live observation, without a cloth rollout."""
from pathlib import Path
import os
import numpy as np
from motion import OPEN, CLOSED
from audit import Checker


class Entry:
    def __init__(self,c,kin):
        lib = Path(os.environ['M5_LIB'])/'intersect.so'
        self.obj = Checker(lib,c,kin,hand_only=True)
        def relative(g):
            p = kin.poses(kin.park,g)
            Ti = np.linalg.inv(p[kin.r.flange]@kin.r.tool)
            return {k:Ti@p[k] for k in self.obj.links}
        self.base = relative(CLOSED)
        second = relative(OPEN)
        self.slide = {k:(second[k]-a)/(OPEN-CLOSED) for k,a in self.base.items()}
        self.labels = np.array(self.obj.names)[np.array(self.obj.pairs)]

    def test(self,T,direction,gap,q,f):
        # Check the final 90 mm of straight entry and the closing sweep against
        # the measured shell and M4 proxies. Run-time motions are rechecked offline.
        d = np.r_[np.arange(.09,.025,-.005),np.arange(.025,.0,-.001),np.zeros(13)]
        g = np.full(len(d),float(gap))
        g[-13:] = np.linspace(gap,CLOSED,13)
        goals = np.tile(T,(len(d),1,1))
        goals[:,:3,3] -= d[:,None]*direction
        poses = {k:goals@(b[None]+self.slide[k][None]*(g-CLOSED)[:,None,None])
                 for k,b in self.base.items()}
        hit = self.obj.audit(poses,np.broadcast_to(q,(len(d),)+q.shape),f)
        ids = np.where((hit>=0).any(axis=0))[0]
        return self.labels[ids].tolist()

    def close(self):
        self.obj.close()
