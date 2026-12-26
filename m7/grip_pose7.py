"""Static sensitivity of trial poses to cloth alignment. Operates only on M5 training states."""
from common7 import root,read,table,teacher
from grip7 import contact
from screen import Entry
from motion import Kinematics,OPEN,CLOSED,basis,unit,tf
from cloth import Grip
from pinch import capture
from audit import Checker
import os
from pathlib import Path
from scipy.spatial.transform import Rotation
import numpy as np

DEPTHS = [.5,1.,1.5,2.,2.5,3.,4.,6.,8.]
BLENDS = [0.,.1,.2,.3,.4,.5,.65,.8,1.]


def targets(q,mesh,ids,old):
    # One face incident on this boundary edge. Its direction points into the sheet.
    a,b = ids
    f = mesh['faces']
    row, = f[((f==a).any(1))&((f==b).any(1))]
    k, = set(row)-{a,b}
    t = unit(q[b]-q[a])
    if t@old[:,0]<0:
        t = -t
    center = (q[a]+q[b])*.5
    new = basis(t,q[k]-center)
    rotvec = Rotation.from_matrix(new@old.T).as_rotvec()
    for u in BLENDS:
        r = Rotation.from_rotvec(u*rotvec).as_matrix()@old
        for depth in DEPTHS:
            yield u,depth,float(u*np.rad2deg(np.linalg.norm(rotvec))),tf(center+r[:,2]*depth*.001,r)


def probe(key,screen,kin,checker):
    src = teacher(key)
    assert read(src/'condition.json')['scene']['split'] in ('train','train_reserve')
    events = read(src/'events.json')
    picks = [e for e in events if e['event']=='close']
    if not picks:
        return []
    with np.load(src/'mesh.npz') as f:
        mesh = {k:f[k] for k in f.files}
    with np.load(src/'frames.npz') as f:
        tm,q0,j0 = [f[k] for k in ('tick','q','j')]
    results = []
    for n,evt in enumerate(picks,1):
        i, = np.flatnonzero(tm==evt['tick'])
        q = q0[i].astype(float)
        token = 'scan' if n==1 else 'rescan'
        choice, = [e['selected'] for e in events if e['event']==token]
        a = choice if n==1 else choice['i']
        edge = [a,a+(31 if n==1 else 1)]
        if evt['method']=='linear_edge':
            assert set(evt['ids'])==set(edge)
        for u,depth,angle,T in targets(q,mesh,edge,np.array(evt['T'])[:3,:3]):
            g = Grip.empty(T,CLOSED)
            grasp = capture(g,q0[i],mesh)
            hit = grasp['method']=='linear_edge' and set(g.ids)==set(edge)
            pairs = screen.test(T,T[:3,2],OPEN if n==1 else .010,q0[i],mesh['faces'])
            clear = hit and not pairs
            labels,valid,ik = [],False,None
            if clear:
                try:
                    joint = kin.solve(T,j0[i,:4],j0[i,4:])
                    tip = kin.fk(joint,CLOSED)
                    np.testing.assert_allclose(tip.tip,T,atol=3.e-8,rtol=0)
                    ik = True
                except (ValueError,np.linalg.LinAlgError):
                    ik = False
                if ik:
                    poses = {k:v[None] for k,v in kin.poses(joint,CLOSED).items()}
                    collision = checker.audit(poses,q0[i:i+1],mesh['faces'])[0]
                    labels = [checker.names[x]+'/'+checker.names[y] for b,(x,y) in zip(collision,checker.pairs) if b>=0]
                    valid = not labels
            results.append(dict(case=key,grasp=n,tick=evt['tick'],edge=a,recorded=evt['method'],
                blend=u,depth_mm=depth,angle_deg=angle,method=grasp['method'],held_edge=hit,
                shell=any(b=='shell' for a,b in pairs),manikin=any(b=='manikin' for a,b in pairs),
                support=any(b in ('pad','pillow','rail') for a,b in pairs),
                sweep=' '.join(a+'/'+b for a,b in pairs),clear=clear,ik=ik,
                closure_intersection=' '.join(labels),feasible_pose=valid,**contact(grasp)))
    return results


def report(rows):
    result = []
    for n in (1,2):
        for u in BLENDS:
            for d in DEPTHS:
                sub = [r for r in rows if r['grasp']==n and r['blend']==u and r['depth_mm']==d]
                row = dict(grasp=n,blend=u,depth_mm=d,closures=len(sub),
                           angle_median=float(np.median([r['angle_deg'] for r in sub])))
                for field in ('held_edge','shell','manikin','support','clear','ik','feasible_pose'):
                    row[field] = sum(bool(r[field]) for r in sub)
                row['bound_before'] = sum(r['feasible_pose'] and r['recorded']=='linear_edge' for r in sub)
                result.append(row)
                print(n,u,d,len(sub),row['clear'],row['ik'],row['feasible_pose'],flush=True)
    return result


def run(o):
    dest = o/'bundle/m7/evidence/development'
    c = read(teacher('tr00')/'config.json')
    k = Kinematics(c)
    screen = Entry(c,k)
    checker = Checker(Path(os.environ['M5_LIB'])/'intersect.so',c,k)
    keys = read(o/'dataset.json')['train']
    data = []
    try:
        for key in keys:
            data.extend(probe(key,screen,k,checker))
            print('STATIC_POSES',key,len(data),flush=True)
    finally:
        checker.close()
        screen.close()
    dest.mkdir(parents=True,exist_ok=True)
    table(dest/'alignment.csv',data)
    table(dest/'alignment_summary.csv',report(data))


if __name__=='__main__':
    run(root())
