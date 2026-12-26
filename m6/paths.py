"""Private M5 reference cursor. Only delta translations can change on the execution arm."""
from dataclasses import dataclass
import numpy as np
from motion import Command, Kinematics, HZ, STRIDE, smooth, blend, line, bend, offset, OPEN
from policy import pose
from worlds import now

LIFT = ('to_knee','turn','place')
COVER = ('spread','to_foot','drape')
ACTIVE = LIFT+COVER


@dataclass(frozen=True)
class Step:
    phase: str
    previous: Command
    current: Command

    @property
    def delta(self):
        return self.current.tip[:3,3]-self.previous.tip[:3,3]


class Path:
    def __init__(self,start,series):
        self.steps = []
        self.n = {}
        self.first = start
        for name,items in series:
            count = 0
            for item in items:
                self.steps.append(Step(name,start,item))
                start = item
                count += 1
            self.n[name] = count
        self.lift = self.steps[0].phase in LIFT


def reset_arm(k,last):
    k.mount(last.j[:4])
    k.at = last


def cover_plan(k,begin):
    # Same M5 waypoints and interpolation. Start after this episode's own actual regrasp.
    reset_arm(k,begin)
    def moves():
        yield 'spread', k.move(pose([.595,-.185,1.111],-52,3),1.6,posture=bend(-.39,.29))
        yield 'to_foot', k.move(pose([.745,-.315,.99],-40,-12),1.5,posture=bend(-.56,.4))
        yield 'drape', k.move(pose([.772,-.373,.938],-21,-16),1.1,posture=bend(-.75,.59))
    return Path(begin,moves())


class ExecutionArm(Kinematics):
    def __init__(self,cfg):
        super().__init__(cfg)
        self.shadow = Kinematics(cfg)
        self.path = None
        self.build_ms = 0.

    def curve(self,knots):
        # The physical approach still uses the M5 stream. Generate the held portion
        # on a private arm, never consuming an active M5 generator during a rollout.
        begin = self.at
        mount = self.support.copy()
        stream = super().curve(knots)
        for _ in range(2):
            yield next(stream)
        t = now()
        reset_arm(self.shadow,begin)
        self.shadow.mount(mount)
        def simulate_mount():
            # M5 ticks computes FK at substeps 1..4, then reuses the already
            # built command at substep 5. Its next swivel SVD sees mount 4/5.
            def samples(seq):
                prev = self.shadow.at
                for cmd in seq:
                    self.shadow.mount(blend(prev.j[:4],cmd.j[:4],(STRIDE-1)/STRIDE))
                    prev = cmd
                    yield cmd
            for key,seq in self.shadow.curve(knots):
                yield key,samples(seq)
        private = simulate_mount()
        for _ in range(2):
            for cmd in next(private)[1]:
                pass
        np.testing.assert_array_equal(self.shadow.at.j,self.at.j)
        self.path = Path(self.at,private)
        self.build_ms = (now()-t)*1000
        for label in LIFT:
            yield label,None

    def prepare_cover(self):
        t = now()
        self.path = cover_plan(self.shadow,self.at)
        self.build_ms = (now()-t)*1000


def advance(k,prev,step,eps):
    # Preserve the seed's redundant elbow motion through a nominal joint increment.
    # Solve again from the actual position and keep torso and orientation unchanged.
    ref,orig = step.current,step.previous
    if not np.any(eps) and np.array_equal(prev.j,orig.j):
        return ref
    goal = ref.requested.copy()
    goal[:3,3] = prev.tip[:3,3]+step.delta+eps
    seed = prev.j[4:]+(ref.j[4:]-orig.j[4:])
    j = k.solve(goal,ref.j[:4],seed)
    cmd = k.fk(j,ref.gap,goal)
    if np.max(np.abs(j-prev.j)*HZ/STRIDE/k.speed)>1.+1.e-9:
        raise ValueError('speed')
    return cmd


def release_stream(k,prev,lift):
    # Translate the *start* of the native withdrawal with the accumulated correction.
    # There is no correction step back to the nominal absolute release point.
    reset_arm(k,prev)
    if lift:
        p = prev.tip[:3,3]+[0.,0.,.046]
        return k.move(pose(p,-92,-32),.30,OPEN,bend(-.047,.908,yaw=.873))
    return k.move(offset(prev.tip,-.044*prev.tip[:3,2]),.25,.018)


def released_target(k,origin,lift,h,prev):
    """First few native M5 withdrawal commands for a predicted early or scheduled release."""
    if lift:
        target = pose(origin.tip[:3,3]+[0.,0.,.046],-92,-32)
        posture = bend(-.047,.908,yaw=.873)
        gap,seconds = OPEN,.30
    else:
        target = offset(origin.tip,-.044*origin.tip[:3,2])
        posture = origin.j[:4]
        gap,seconds = .018,.25
    u = smooth(h/int(np.ceil(seconds*HZ/STRIDE)))
    goal = line(origin.tip,target,u)
    j = k.solve(goal,blend(origin.j[:4],posture,u),prev.j[4:])
    cmd = k.fk(j,blend(origin.gap,gap,u),goal)
    if (np.max(np.abs(j-prev.j)*HZ/STRIDE/k.speed)>1.+1.e-9
            or np.any(abs(cmd.gap-prev.gap)*HZ/STRIDE/2>k.slider[:,2])):
        raise ValueError('speed')
    return cmd


def enough(phase,covered,total,x):
    return phase in ('to_foot','drape') and covered/total>=.987 and x>.690
