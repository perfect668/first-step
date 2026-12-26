"""H1 kinematic commands. URDF base and the calibrated M4 tool never move within their mounts."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation as R
from assets import robot
from h1 import tf

HZ, STRIDE = 120, 5
OPEN, CLOSED = .048, .004
SUPPORT = ['Calf_joint', 'Thigh_joint', 'Waist_joint', 'Chest_joint']


def bend(a=-.85, b=.70, lean=0., yaw=0.):
    # Absolute inclinations of the two support links and chest in the sagittal plane.
    return np.array([a, b-a-np.pi/2, lean-b, yaw])


def unit(x):
    return x / np.linalg.norm(x)


def blend(a, b, s):
    return a + s*(b-a)


def smooth(s):
    return s*s*(3-2*s)


def rotate(a, b, s):
    rel = R.from_matrix(b @ a.T).as_rotvec()
    return R.from_rotvec(rel*s).as_matrix() @ a


def line(a, b, s):
    return tf(blend(a[:3,3], b[:3,3], s), rotate(a[:3,:3], b[:3,:3], s))


def basis(x, z):
    y = unit(np.cross(z, x))
    return np.column_stack([x, y, np.cross(x, y)])


def tilted(angle):
    return R.from_euler('x',angle,degrees=True).apply([0.,1.,0.])


def offset(T, v):
    return tf(T[:3,3]+v, T[:3,:3])


@dataclass
class Command:
    j: np.ndarray
    gap: float
    tip: np.ndarray
    requested: np.ndarray


class Kinematics:
    def __init__(self, cfg):
        r = self.r = robot(cfg)
        self.names = SUPPORT + r.arm
        self.lo, self.hi, self.speed = np.array([r.limits[k] for k in self.names]).T
        self.slider = np.array([r.limits[f'R_gripper_joint{i}'] for i in (1,2)])
        self.park = np.r_[[r.home[k] for k in SUPPORT],cfg['h1']['park']]
        self.support = None
        self.at = self.fk(self.park, OPEN)

    def mount(self, posture):
        r = self.r
        if not np.array_equal(posture, self.support):
            self.support = posture.copy()
            r.home.update(dict(zip(SUPPORT,posture)))
            r.base = r.poses(self.park[4:], OPEN)['AR5-5_07R_base']

    def poses(self, j, gap):
        self.mount(j[:4])
        return self.r.poses(j[4:], gap)

    def fk(self, j, gap, goal=None):
        self.mount(j[:4])
        if not np.all((self.lo<=j)&(j<=self.hi)) or not np.all(
                (self.slider[:,0]<=gap/2)&(gap/2<=self.slider[:,1])):
            raise ValueError(('range',j,gap))
        T = self.r.forward(j[4:])[0]
        return Command(j,float(gap),T,T.copy() if goal is None else goal)

    def solve(self, goal, posture=None, seed=None):
        posture = self.at.j[:4] if posture is None else posture
        seed = self.at.j[4:] if seed is None else seed
        self.mount(posture)
        q,T = self.r.solve(goal, seed)
        if np.max(abs(T-goal))>2e-8:
            raise ValueError(('residual',goal,T))
        return np.r_[posture,q]

    def step(self, cmd):
        ratio = abs(cmd.j-self.at.j)*HZ/STRIDE/self.speed
        if ratio.max()>1+1e-9 or (abs(cmd.gap-self.at.gap)*.5*HZ/STRIDE>self.slider[:,2]).any():
            raise ValueError(('speed',ratio))
        self.at = cmd
        return cmd

    def joint(self, dest, seconds, gap=OPEN):
        a = self.at
        n = max(1, int(np.ceil(max(seconds,1.65*np.max(abs(dest-a.j)/self.speed))*HZ/STRIDE)))
        for i in range(1,n+1):
            u = smooth(i/n)
            yield self.step(self.fk(blend(a.j,dest,u), blend(a.gap,gap,u)))

    def move(self, goal, seconds, gap=None, posture=None, ease=smooth, ref=None):
        a = self.at
        if gap is None:
            gap = a.gap
        if posture is None:
            posture = a.j[:4]
        n = max(1, int(np.ceil(seconds*HZ/STRIDE)))
        for i in range(1,n+1):
            u = ease(i/n)
            T = line(a.tip,goal,u)
            seed = self.at.j[4:]
            if ref is not None:
                # Use arm redundancy for elbow swivel, retaining an exact tool target.
                aim = blend(a.j[4:],np.array(ref),u)
                jac = self.r.forward(seed)[1]
                null = np.linalg.svd(jac,full_matrices=True)[2][-1]
                seed = seed+null*np.clip(null@(aim-seed),-.12,.12)
            j = self.solve(T,blend(a.j[:4],posture,u),seed)
            yield self.step(self.fk(j,blend(a.gap,gap,u),T))

    def keep(self, seconds, gap=None):
        yield from self.joint(self.at.j, seconds, self.at.gap if gap is None else gap)

    def ticks(self, last, cmd):
        # 24 Hz commands, linearly interpolated joints at the simulator rate.
        for i in range(1,STRIDE+1):
            u = i/STRIDE
            yield cmd if i==STRIDE else self.fk(blend(last.j,cmd.j,u),blend(last.gap, cmd.gap, u))


    def curve(self, knots):
        """One smooth sweep with zero endpoint rates, split into named command intervals."""
        from scipy.interpolate import CubicSpline
        import itertools
        a = self.at
        points = [np.r_[a.tip[:3,3],np.zeros(3),a.j]]
        ns = []
        for label,T,post,duration,ref in knots:
            rel = R.from_matrix(T[:3,:3]@a.tip[:3,:3].T).as_rotvec()
            points.append(np.r_[T[:3,3],rel,post,ref])
            ns.append(int(np.ceil(duration*HZ/STRIDE)))
        path = CubicSpline(np.cumsum([0]+ns),np.array(points),bc_type='clamped')
        def stepper():
            for i in range(1,sum(ns)+1):
                row = path(i)
                goal = tf(row[:3],R.from_rotvec(row[3:6]).as_matrix()@a.tip[:3,:3])
                arm = self.at.j[4:]
                null = np.linalg.svd(self.r.forward(arm)[1],full_matrices=True)[2][-1]
                seed = arm+null*np.clip(null@(row[10:]-arm),-.1,.1)
                j = self.solve(goal,row[6:10],seed)
                yield self.step(self.fk(j,a.gap,goal))
        stream = stepper()
        for (label,*_),n in zip(knots,ns):
            yield label,itertools.islice(stream,n)
