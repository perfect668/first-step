"""Only the shared rotation, support posture, gap and phase schedule survive handoff."""
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import CubicSpline
from motion import Kinematics,tf,rotate,blend,bend,smooth,R,STRIDE,HZ
from paths import enough
from policy import pose
from common7 import STAGES,REMOVE,RETURN,LENGTHS

@dataclass(frozen=True)
class Frame:
    phase: str
    cursor: int
    rotation: np.ndarray
    support: np.ndarray


class Schedule:
    def __init__(self,lift,anchor):
        self.lift = lift
        self.frames = []
        self.anchor = anchor.copy()

    @classmethod
    def removal(cls,origin,anchor,knots):
        # Consume only durations, orientation and four support joints.
        # Neither a translation spline nor a future arm command is constructed.
        p = cls(True,anchor)
        base = origin.tip[:3,:3]
        n = [int(np.ceil(dt*24)) for _,_,_,dt in knots]
        assert tuple(n[2:])==LENGTHS[:3]
        data = [np.r_[np.zeros(3),origin.j[:4]]]
        for label,rotation,post,_ in knots:
            data.append(np.r_[R.from_matrix(rotation@base.T).as_rotvec(),post])
        times = np.cumsum([0]+n)
        val = CubicSpline(times,data,bc_type='clamped')
        for stage in range(2,len(knots)):
            for t in range(n[stage]):
                z = val(times[stage]+t+1)
                p.frames.append(Frame(knots[stage][0],t,R.from_rotvec(z[:3]).as_matrix()@base,z[3:]))
        return p

    @classmethod
    def cover(cls,origin):
        p = cls(False,origin.tip[:3,3])
        start,support = origin.tip[:3,:3],origin.j[:4]
        goals = [(-52,3,bend(-.39,.29)),(-40,-12,bend(-.56,.4)),(-21,-16,bend(-.75,.59))]
        for phase,n,(angle,yaw,next_posture) in zip(RETURN,LENGTHS[3:],goals):
            dst = pose([0.,0.,0.],angle,yaw)[:3,:3]
            for t in range(n):
                u = smooth((t+1)/n)
                p.frames.append(Frame(phase,t,rotate(start,dst,u),blend(support,next_posture,u)))
            start,support = dst,next_posture
        return p


class StudentArm(Kinematics):
    def curve(self,knots):
        # M5 still owns the initial lift and rim crossing. End its generator
        # *before* the teacher starts any of the three translations.
        origin = self.at
        it = super().curve(knots)
        for expected in ('lift_edge','clear_rim'):
            phase,commands = next(it)
            assert phase==expected
            yield phase,commands
        it.close()
        rotations = [(key,t[:3,:3].copy(),post,dt) for key,t,post,dt,_ in knots]
        self.schedule = Schedule.removal(origin,self.at.tip[:3,3],rotations)
        for phase in REMOVE:
            yield phase,None


def command(k,prev,frame,delta):
    # No M5 position, arm target or joint increment. One local seed from the
    # actual configuration, with a wrist-limit barrier during the cross-bed sweep.
    if not np.isfinite(delta).all():
        raise ValueError('nonfinite displacement')
    goal = tf(prev.tip[:3,3]+delta,frame.rotation)
    arm = prev.j[4:].copy()
    if frame.phase in REMOVE:
        k.mount(prev.j[:4])
        jac = k.r.forward(arm)[1]
        null = np.linalg.svd(jac,full_matrices=True)[2][-1]
        lo,hi = k.lo[4:],k.hi[4:]
        x = (2.*arm-hi-lo)/(hi-lo)
        repel = -x/(1.01-x*x)
        arm += null*np.clip(.07*(null@repel),-.09,.09)
    j = k.solve(goal,frame.support,arm)
    cmd = k.fk(j,prev.gap,goal)
    if np.max(np.abs(cmd.j-prev.j)*HZ/STRIDE/k.speed)>1.+1.e-9:
        raise ValueError('arm speed limit')
    return cmd
