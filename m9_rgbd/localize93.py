"""Localize first finger/blanket intersections, without altering the M5 audit.

M5 stores one intersecting face per link pair and tick. At each recorded first
contact of each stage, enumerate all intersecting faces using the same library,
poses and coordinates. This cannot test friction, contact force or tearing.
"""
from collections import defaultdict
from pathlib import Path
import argparse,os
import numpy as np
from common9 import Z,read,load,sha,dump,table
from evaluate93 import GROUPS,FINGERS,select
from audit import Checker,forward
from motion import Kinematics
from clock7 import unpack
from simulation import stable

LIMITS=('rms_mm_s','rms_extent_mm','max_extent_mm')

def encode(values):
    return ' '.join(map(str,sorted(set(values))))

def overlapping(checker,poses,q,faces,finger):
    """Remove just the returned face after each query, until none remain."""
    pair=(checker.names.index(finger),checker.names.index('shell'))
    keep=checker.pairs
    assert pair in keep
    remain=np.arange(len(faces))
    hits=[]
    try:
        checker.pairs=[pair]
        while len(remain):
            hit=checker.audit(poses,q,faces[remain])
            assert hit.shape==(1,1)
            j=int(hit[0,0])
            if j<0:break
            hits.append(int(remain[j]))
            remain=np.delete(remain,j)
    finally:checker.pairs=keep
    return hits

def review_windows(p,c,rec,out):
    states=read(p/'states.json')
    e=load(p/'windows.npz')
    limits=c['settling']
    for stage in ('S0','S1','S2'):
        if stage not in states:
            assert rec[stage+'_tick'] is None
            continue
        row=states[stage]
        x=row['window']
        t=int(row['tick'])
        assert rec[stage+'_tick']==t and bool(rec[stage+'_stable'])==row['stable']==bool(stable(x,c))
        span=e[stage+'_extent']
        worst=int(np.argmax(span))
        assert len(span)==1891 and abs(float(span[worst])-x['max_extent_mm'])<.0001
        assert len(e[stage+'_tick'])==int(limits['window'])+1
        exceeded=[k for k in LIMITS if x[k]>limits[k]]
        out['settling'].append(dict(key=rec['key'],group=rec['group'],stage=stage,tick=t,stable=int(row['stable']),
            first_tick=int(e[stage+'_tick'][0]),**x,**{'limit_'+k:limits[k] for k in LIMITS},
            exceeded=encode(exceeded),worst_material_id=worst,row_i=worst//31,column_j=worst%31,
            vertices_over_extent_limit=int((span>limits['max_extent_mm']).sum())))

def inspect(p,r,out):
    assert r['proof']==sha(p/'complete.json')
    cfg=read(p/'config.json')
    review_windows(p,cfg,r,out)
    if r['first_finger'] is None:
        assert r['finger_ticks']==0
        return
    t=load(p/'motion.npz')
    log=load(p/'intersections.npz')
    mesh=load(p/'mesh.npz')
    f=mesh['faces']
    rest=mesh['rest']
    q=unpack(p/'q120.zst')
    releases=select(read(p/'events.json'),'release')
    np.testing.assert_array_equal(t['tick'],log['tick'])
    assert len(q)==len(log['tick']) and t['tick'][0]==1440 and len(f)==3600
    cols={j:a for j,(a,b) in enumerate(log['pairs']) if b=='shell' and a in FINGERS}
    hit=log['first_face'][:,list(cols)]>=0
    assert len(cols)==4 and int(hit.any(1).sum())==r['finger_ticks']
    both=np.flatnonzero(hit.any(1))
    assert int(t['tick'][both[0]])==r['first_finger']
    kin=Kinematics(cfg)
    library=Path(os.environ['M5_LIB'])/'intersect.so'
    db=Checker(library,cfg,kin)
    try:
        mark=r['S1_tick'] if r['S1_tick'] is not None else r['last_tick']+1
        for stage,lower,upper in [(1,1440,mark),(2,mark,r['last_tick']+1)]:
            xs=both[(t['tick'][both]>=lower)&(t['tick'][both]<upper)]
            if not len(xs):continue
            i=xs[0]
            tick=int(t['tick'][i])
            phase=str(t['phase'][i])
            poses=forward(kin,t['j'][i:i+1],t['gap'][i:i+1])
            close=r['g%d_tick'%stage]
            release=releases[stage-1]['tick'] if len(releases)>=stage else None
            selected=set(r['g%d_edge'%stage] or [])
            held=set(t['ids'][i,:int(t['count'][i])].tolist())
            assert all(0<=u<len(rest) for u in held)
            material=set()
            incident=set()
            collision=set()
            fingers=set()
            case=dict(key=r['key'],group=r['group'],grasp=stage,tick=tick,phase=phase)
            for j,name in cols.items():
                idx=int(log['first_face'][i,j])
                faces=overlapping(db,poses,q[i:i+1],f,name)
                assert bool(faces)==(idx>=0)
                if idx<0:continue
                assert idx in faces
                fingers.add(name)
                for face in sorted(faces):
                    vertices=set(map(int,f[face]))
                    material.update(vertices)
                    collision.add(face)
                    if vertices&held:incident.add(face)
                    coords=(q[i,f[face]].astype('d')-t['tip'][i,:3,3])@t['tip'][i,:3,:3]*1e3
                    out['onset_faces'].append(dict(**case,link=name,face=face,recorded_first=int(idx==face),
                        tri=encode(vertices),bound=encode(held),shared_bound=encode(vertices&held),
                        selected=encode(selected),shared_selected=encode(vertices&selected),
                        closest_to_bound_rest_mm=min((1000.*np.linalg.norm(rest[a]-rest[b]) for a in vertices for b in held),default=None),
                        **{axis+'_'+key:float(op(coords[:,ii])) for ii,axis in enumerate('xyz') for key,op in [('min',np.min),('max',np.max)]}))
            assert collision and fingers and material
            out['onsets'].append(dict(**case,primary=r['primary'],stage_hit_ticks=len(xs),last_hit_tick=int(t['tick'][xs[-1]]),
                close_tick=close,release_tick=release,relative_close=tick-close if close is not None else None,
                relative_release=tick-release if release is not None else None,links=encode(fingers),
                faces=len(collision),incident_faces=len(incident),nonincident_faces=len(collision-incident),
                held=encode(held),target=encode(selected),bound_vertices_touched=encode(held&material),
                target_vertices_touched=encode(selected&material),gap_mm=1000*float(t['gap'][i]),
                any_bound_shared=int(bool(incident)),all_bound_shared=int(collision==incident)))
    finally:db.close()

def run(root,records,dest):
    out=defaultdict(list)
    for j,r in enumerate(records):
        inspect(root/r['key']/r['group'],r,out)
        if (j+1)%4==0:print('Localized',j+1,'episodes',len(out['onsets']),'stage onsets',flush=True)
    for index,name in enumerate(('onsets','onset_faces','settling')):
        if out[name]:table(dest/(name+'.csv'),out[name])
    dump(dest/'onset_check.json',dict(episodes=len(records),source=sha(__file__),
         lib=sha(Path(os.environ['M5_LIB'])/'intersect.so'),counts={k:len(v) for k,v in out.items()},
         hashes={k:sha(dest/(k+'.csv')) for k,v in out.items() if v}))

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--dev',action='store_true')
    args=a.parse_args()
    root=Z/('dev/gpilot' if args.dev else 'formal')
    s=root/'audit' if args.dev else Z/'summary'
    records=read(s/'episodes.json')
    assert len(records)==(4 if args.dev else 80)
    dest=s/'online'
    dest.mkdir(exist_ok=True)
    run(root,records,dest)
if __name__=='__main__':main()
