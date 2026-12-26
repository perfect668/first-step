"""Post-hoc static insertion checks on *training* closures. No policy or dynamics changes."""
import argparse
from pathlib import Path
import numpy as np
from common7 import root,read,dump,sha,table,teacher
from motion import Kinematics,CLOSED,OPEN
from screen import Entry
from cloth import Grip
from pinch import capture
from assets import visuals

OFFSETS_MM = [0.,.25,.5,1.,2.,3.,4.,6.,8.]
# X = +/- 8 mm in the original M5 slot. A translation along +Z moves
# the observed hem deeper in the pad frame without changing the slot.
def contact(measurement):
    if measurement['method']!='linear_edge':
        return {}
    p = np.array(measurement['samples_m'])*1000.
    np.testing.assert_allclose(p[:,0],[-8.,8.],rtol=0,atol=1.e-6)
    depth = -p[:,2]
    transverse = 2.-np.abs(p[:,1])
    return dict(min_z_mm=depth.min(),max_z_mm=depth.max(),side_mm=transverse.min(),
                margin_mm=min(depth.min(),12-depth.max(),transverse.min()))


def inner_faces(kin,screen):
    result = {}
    for name,v,_ in visuals(kin.r):
        if name not in ('R_gripper_link1','R_gripper_link2'):
            continue
        T = screen.base[name]
        p = (v.reshape(-1,3)@T[:3,:3].T+T[:3,3])*1000
        wall = p[np.abs(np.abs(p[:,1])-2.)<1.e-3]
        assert len(wall)
        result[name] = dict(tip_mm=float(p[:,2].max()),plane_min_mm=wall.min(0),
                            plane_max_mm=wall.max(0),vertices=len(wall))
        assert abs(p[:,2].max())<1.e-3
    assert len(result)==2
    return result


def simulate(case,screen):
    src = teacher(case)
    cond = read(src/'condition.json')
    assert cond['scene']['split'] in ('train','train_reserve') and cond['group']=='A'
    closes = [e for e in read(src/'events.json') if e['event']=='close']
    records = []
    with np.load(src/'mesh.npz') as f:
        mesh = {k:f[k] for k in f.files}
    with np.load(src/'frames.npz') as f:
        tick,tip,gap,q = [f[k] for k in ('tick','tip','gap','q')]
    for n,event in enumerate(closes,1):
        i, = np.flatnonzero(tick==event['tick'])
        np.testing.assert_allclose(tip[i],event['T'],atol=1.e-12)
        assert abs(gap[i]-CLOSED)<1.e-9
        for change in OFFSETS_MM:
            T = tip[i].copy()
            T[:3,3] += change*.001*T[:3,2]
            g = Grip.empty(T,CLOSED)
            grasp = capture(g,q[i],mesh)
            if not change:
                assert g.ids.tolist()==event['ids'] and grasp['method']==event['method']
                if event['ids']:
                    np.testing.assert_allclose(grasp['samples_m'],event['samples_m'],atol=1.e-10)
            direction = np.array([0.,1.,0.]) if n==1 else T[:3,2]
            width = OPEN if n==1 else .010
            hits = screen.test(T,direction,width,q[i],mesh['faces'])
            shell = any(b=='shell' for a,b in hits)
            human = any(b=='manikin' for a,b in hits)
            support = any(b in ('pad','pillow','rail') for a,b in hits)
            edge = grasp['method']=='linear_edge'
            unchanged = edge and event['ids']==g.ids.tolist()
            r = dict(case=case,grasp=n,tick=event['tick'],offset_mm=change,
                     recorded=event['method'],recorded_ids=' '.join(map(str,event['ids'])),
                     capture=grasp['method'],bound=' '.join(map(str,g.ids)),same_edge=unchanged,
                     original_linear=event['method']=='linear_edge',linear=edge,
                     blanket=shell,manikin=human,support=support,sweep_collision=bool(hits),
                     screened=edge and not hits,identical_screened=unchanged and not hits,
                     pairs=' '.join(a+'/'+b for a,b in hits),**contact(grasp))
            records.append(r)
    return records


def summarize(records):
    output = []
    for n in (1,2):
        for offset in OFFSETS_MM:
            rows = [r for r in records if r['grasp']==n and r['offset_mm']==offset]
            d = dict(grasp=n,offset_mm=offset,closures=len(rows))
            for key in ('original_linear','linear','same_edge','blanket','manikin','support',
                        'sweep_collision','screened','identical_screened'):
                d[key] = sum(bool(r[key]) for r in rows)
            d['screened_new'] = sum(not r['original_linear'] and r['screened'] for r in rows)
            for field in ('min_z_mm','margin_mm'):
                x = [r[field] for r in rows if field in r]
                if x:
                    for label,p in [('min',0),('p05',5),('median',50),('p95',95),('max',100)]:
                        d[field+'_'+label] = float(np.percentile(x,p))
            output.append(d)
    return output


def run(o,out):
    keys = read(o/'dataset.json')['train']
    c = read(teacher('tr00')/'config.json')
    k = Kinematics(c)
    screen = Entry(c,k)
    inputs,rows = {},[]
    try:
        geom = inner_faces(k,screen)
        for key in keys:
            inputs[key] = {a:sha(teacher(key)/a) for a in ('frames.npz','events.json','mesh.npz')}
            rows.extend(simulate(key,screen))
    finally:
        screen.close()
    out.mkdir(parents=True,exist_ok=True)
    table(out/'insertion.csv',rows)
    stats = summarize(rows)
    table(out/'insertion_summary.csv',stats)
    dump(out/'insertion.json',dict(scope='Frozen close-time geometry of training teacher only. '
        'Extra axial translation. M5 hand-only straight approach and closure screen. '
        'No friction, damage, load capacity, inverse kinematics or new task outcomes.',
        sources=inputs,n=len(keys),geometry=geom,offsets_mm=OFFSETS_MM,records=len(rows)))
    print('STATIC_TRAINING_ONLY',len(keys),len(rows),flush=True)
    for r in stats:
        print(r['grasp'],r['offset_mm'],r['closures'],r['linear'],r['blanket'],r['manikin'],
              r['support'],r['screened'],r['identical_screened'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    a = p.parse_args()
    run(root(),a.out or root()/'bundle/m7/evidence/development')
