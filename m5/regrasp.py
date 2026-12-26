"""Search the exposed foot hem in the current, settled state."""
import numpy as np
from assess import roof
from motion import OPEN, CLOSED, bend, unit, tf, basis, tilted, offset
from policy import pose


def observe_edge(q,i,angle):
    q = q.astype(float,copy=False)
    pt = (q[i]+q[i+1])*.5
    t = unit(q[i+1]-q[i])
    n = unit(np.cross(t,q[i-30]-pt))
    rot = basis(-t,tilted(angle))
    return dict(i=int(i),p=pt,t=t,normal=n,inward=np.cross(n,t),R=rot,angle=angle)


def aim(row,depth=.00040):
    r = row['R']
    return tf(row['p']+r[:,2]*depth,r)


def search(s):
    q = s.q.astype(float)
    f = s.env.mesh['faces']
    upper = []
    for i in s.env.mesh['foot'][:-1]:
        row = observe_edge(q,i,-42.)
        p = row['p']
        if p[1]>.12 or not .18<p[0]<.68 or row['normal'][2]<.55 or row['t'][0]<.45:
            continue
        probe = p+np.array([[-.008],[0.],[.008]])*row['t']
        other = f[~((f==i).any(1)&(f==i+1).any(1))]
        above = roof(q,other,probe[:,:2])
        room = np.minimum(probe[:,2]-above,.125).min()
        if room<.009:
            continue
        center = .5*(s.cfg['target']['from_x']+s.cfg['target']['to_x'])
        for angle in (-42.,-52.,-32.):
            row = observe_edge(q,i,angle)
            alignment = row['R'][:,1]@row['normal']
            if alignment<.45 or row['R'][:,2]@row['inward']<.42:
                continue
            cost = abs(p[0]-(center-.09))+.018*abs(angle+42)/10+.13*p[1]-.22*min(.05,room)
            upper.append(dict(**row,cost=cost,clearance=room,alignment=alignment))
    return sorted(upper,key=lambda x:x['cost'])


def cover(s):
    k = s.kin
    options = search(s)
    for row in options:
        try:
            entry = aim(row)
            row['blocked'] = s.guard.test(entry,entry[:3,2],.010,s.q,s.env.mesh['faces'])
            if row['blocked']:
                continue
            pre = offset(entry,-.185*entry[:3,2])
            ref = [1.1,.72,-.05,1.65,-.52,-.12,.51]
            j0 = k.solve(pre,bend(-.48,.41,yaw=.06),np.array(ref))
            j1 = k.solve(entry,bend(-.54,.51,yaw=.12),j0[4:])
            # Only kinematics on a frozen observation. No EnJade stepping.
            if j1[7]<.32:
                row['rejected'] = 'near straight elbow'
                continue
            last = k.at
            try:
                list(k.move(pre,1.65,.010,bend(-.48,.41,yaw=.06),ref=ref))
                list(k.move(offset(entry,-.025*entry[:3,2]),1.35,.010,bend(-.54,.51,yaw=.12)))
                list(k.move(entry,.5))
            finally:
                k.at = last
                k.mount(last.j[:4])
            break
        except ValueError:
            row['rejected'] = 'IK or speed'
            continue
    else:
        s.note('rescan',selected=None,candidates=options)
        raise ValueError('no exposed foot edge')
    s.note('rescan',selected=row,candidates=options)
    def track(follow=False):
        a = observe_edge(s.q,row['i'],row['angle'])
        s.note('retarget',measurement=a)
        T = aim(a)
        if follow:
            from motion import rotate, R
            rot = k.at.tip[:3,:3]
            angle = R.from_matrix(T[:3,:3]@rot.T).magnitude()
            T[:3,:3] = rotate(rot,T[:3,:3],min(1.,.035/max(angle,1.e-9)))
        return T
    s.play('reorient',k.move(pre,1.65,.010,bend(-.48,.41,yaw=.06),ref=ref))
    t = track()
    s.play('reach_fold',k.move(offset(t,-.025*t[:3,2]),1.35,.010,bend(-.54,.51,yaw=.12)))
    s.play('insert',k.move(track(),.50))
    for i in range(6):
        width = .010-(i+1)*.001
        s.play('reclose' if i==5 else 'refine',k.move(track(True),1/24,width),close=i==5)
    if not len(s.grip.ids):
        raise ValueError('empty second pinch')
    def go(phase,p,ang,yaw,post,duration,release=False):
        s.play(phase,k.move(pose(p,ang,yaw),duration,.018 if release else None,post),release=release)
    p = k.at.tip[:3,3]
    go('free_fold',p+[.05,-.025,.16],-55,12,bend(-.4,.36,yaw=.09),1.5)
    go('spread',[.595,-.185,1.111],-52,3,bend(-.39,.29),1.6)
    def enough(state):
        cov = state.fraction()
        state.note('spread_check',fraction=cov)
        return cov>=.987 and state.last.tip[0,3]>.690
    s.play('to_foot',k.move(pose([.745,-.315,.99],-40,-12),1.5,posture=bend(-.56,.4)),until=enough)
    if not enough(s):
        s.play('drape',k.move(pose([.772,-.373,.938],-21,-16),1.1,posture=bend(-.75,.59)),until=enough)
    s.play('release',k.move(offset(k.at.tip,-.044*k.at.tip[:3,2]),.25,.018),release=True)
    s.play('clear_foot',k.move(offset(k.at.tip,[-.034,-.094,.023]),.8,OPEN))
    s.play('park',k.joint(k.park,2.45))
    s.settle('S2')
