"""Causal rule policy for a free near edge. All measurements are in world metres."""
import numpy as np
from motion import tf, unit, basis, tilted, offset, bend, OPEN, CLOSED, R


def frame(q, i, m=31):
    p = q[i]
    t = unit(q[i+m]-q[i-m])
    n = unit(np.cross(t,q[i+1]-p))
    return t, np.cross(n,t), n


def near_plan(q, mesh, target, edge=True, tracked=None):
    q = q.astype(float, copy=False)
    rows = []
    center = (target['from_x']+target['to_x'])/2
    if edge:
        # Load the footward end of the calf to move the free corner with it.
        center = target['to_x']-.038
    for i in mesh['near'][1:-1]:
        p = (q[i]+q[i+31])*.5 if edge else q[i]
        if tracked is not None and i!=tracked:
            continue
        if tracked is None and (not target['from_x']<p[0]<target['to_x'] or p[1]>-.312):
            continue
        t, u, n = frame(q,i)
        if edge:
            t = unit(q[i+31]-q[i])
            n = unit(np.cross(t,q[i+1]-q[i]))
            u = np.cross(n,t)
        pitch = np.degrees(np.arctan2(u[2],u[1]))
        angle = float(np.clip((pitch-45)*.50,-12,0))
        rot = basis(-t,tilted(angle))
        dot = float(rot[:,1]@n)
        if tracked is None and (dot<.38 or u@rot[:,2]<.45):
            continue
        cost = abs(p[0]-center)+.012*(1-dot)
        rows.append(dict(i=int(i),p=p,t=t,inward=u,normal=n,angle=angle,normal_dot=dot,cost=cost,R=rot))
    return sorted(rows,key=lambda r:r['cost'])


def first_pick(s, miss=False, edge=True):
    k = s.kin
    def sense(tracked=None):
        return near_plan(s.q,s.env.mesh,s.cfg['target'],edge,tracked)
    def aim(row,depth=.00065):
        r = row['R']
        return tf(row['p']+r[:,2]*depth+[0.,-.066 if miss else 0.,0.],r)
    plans = sense()
    for row in plans:
        row['blocked'] = s.guard.test(aim(row),np.array([0.,1.,0.]),OPEN,s.q,s.env.mesh['faces'])
        if row['blocked']:
            continue
        try:
            go = k.solve(offset(aim(row),[0.,-.092,0.]),bend())
            k.solve(aim(row),bend(),go[4:])
            break
        except ValueError:
            continue
    else:
        raise ValueError('no feasible near edge')
    s.note('scan',selected=row['i'],candidates=plans)
    def refresh(depth=.00065):
        updated = sense(row['i'])[0]
        s.note('aim',measurement=updated,goal=aim(updated,depth))
        return aim(updated,depth)
    s.play('lower',k.joint(go,1.85))
    s.play('approach',k.move(offset(refresh(),[0.,-.014,0.]),.65))
    s.play('align',k.move(refresh(),.30))
    s.play('narrow',k.move(refresh(.0003),4/24,.008))
    s.play('close',k.move(refresh(.00023),2/24,CLOSED),close=True)


def test_policy(s, miss):
    first_pick(s,miss,edge=not miss)
    k = s.kin
    if (len(s.grip.ids)==0) != miss:
        raise ValueError('unexpected close result')
    s.play('lift',k.move(offset(k.at.tip,[0.,0.,.050]),.50))
    s.play('hold',k.keep(.375))
    s.play('open',k.move(offset(k.at.tip,[0.,-.034,0.]),2/24,OPEN,ease=lambda x:x),release=True)
    s.play('withdraw',k.move(offset(k.at.tip,[0.,-.071,.018]),.55))
    s.play('park',k.joint(k.park,1.85))
    s.settle('end')


def pose(p, angle, yaw):
    r = R.from_euler('z',yaw,degrees=True)
    return tf(p,basis(r.apply([-1.,0.,0.]),r.apply(tilted(angle))))


def full(s):
    from regrasp import cover
    k = s.kin
    first_pick(s)
    if not len(s.grip.ids):
        raise ValueError('empty first pinch')

    def go(stage, p, angle, yaw, posture, duration, ref, release=False):
        cmds = k.move(pose(p,angle,yaw),duration, OPEN if release else None,posture,ref=ref)
        s.play(stage,cmds,release=release)

    # Position and arm swivel via points of the same causal rule in all three trials.
    # The first two waypoints follow the measured edge. Others are in bed coordinates.
    p = k.at.tip[:3,3]
    v,top,side,rot = 1.35,1.324,.35,-32.
    xx,y,z = .165,.345,.994
    knots = []
    def pt(label,xyz,ang,yaw,post,sec,ref):
        knots.append((label,pose(xyz,ang,yaw),post,v*sec,ref))
    pt('lift_edge',p+[-.005,-.012,.135],-40,0,bend(-.74,.60),.95,[.25,.85,.95,1.7,-1.4,-.1,.1])
    pt('clear_rim',[p[0]-.036,-.265,1.045],-62,-4,bend(-.52,.40),.96,[1.2,.64,.4,1.83,-.5,.3,.9])
    pt('to_knee',[.454,-.086,top],-76,rot*.32,bend(-.38,.43,yaw=.18),1.15,[1.93,.8,-.95,1.42,.18,.07,.7])
    pt('turn',[side,.135,top-.046],-84,rot*.68,bend(-.26,.63,yaw=.57),1.2,[1.97,.8,-1.2,1.,.6,.4,1.05])
    pt('place',[xx,y,z],-92,rot,bend(-.047,.908,yaw=.873),1.6,[2.,.62,-1.38,.9,.6,.62,1.05])
    for phase,cmd in k.curve(knots):
        s.play(phase,cmd)
    go('let_go',[xx,y,z+.046],-92,rot,bend(-.047,.908,yaw=.873),.30,None,True)
    go('clear_fold',[.19,.26,1.119],-88,22,bend(-.14,.78,yaw=.80),1.28,[2.,.66,-1.28,1.04,.45,.55,1.1])
    go('return',[.31,.045,1.155],-82,13,bend(-.32,.58,yaw=.53),1.6,[2,.9,-1.2,1.03,.54,.4,.96])
    go('withdraw',[.405,-.16,1.13],-67,6,bend(-.35,.33,yaw=.14),1.4,[1.72,.84,-.65,1.53,.1,.18,.7])
    go('stand_by',[.455,-.4,1.026],-46,0,bend(-.48,.25),1.55,[.34,.61,.47,1.84,-.65,-.25,.60])
    s.settle('S1')
    cover(s)
