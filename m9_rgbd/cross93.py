"""First finger/sheet intersection coordinates computed from archived meshes.

Take each first hit independently identified by the M5 library. Intersect the
three edges of each triangle with the opposite triangle in both directions.
The resulting lines are expressed in the right TCP at that 120 Hz pose. This
is retrospective geometry only. The original collision record is authoritative.
"""
import argparse
from common9 import Z,read,load,rows,dump,sha,table
import numpy as np
from collections import defaultdict
from assets import visuals
from audit import forward
from motion import Kinematics
from clock7 import unpack

def intersections(a,b):
    """Find segment/triangle intersections for non-coplanar triangle pairs.
    Both a and b are arrays of (n,3,3), all coordinates tool mm.
    """
    axes=np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0])
    norm=np.linalg.norm(axes,axis=1)
    axes=axes/np.maximum(norm,1.e-20)[:,None]
    lo=a
    hi=np.roll(a,-1,axis=1)
    start=np.einsum('nkj,nj->nk',lo-b[:,0:1],axes)
    end=np.roll(start,-1,axis=1)
    i,j=np.nonzero((np.minimum(start,end)<=1.e-8)&(np.maximum(start,end)>=-1.e-8)&(abs(start-end)>1.e-12)&(norm[:,None]>1.e-12))
    u=start[i,j]/(start[i,j]-end[i,j])
    x=lo[i,j]+u[:,None]*(hi[i,j]-lo[i,j])
    tri=b[i]
    w=np.roll(tri,-1,axis=1)-tri
    s=np.einsum('nkj,nj->nk',np.cross(w,x[:,None]-tri),axes[i])
    keep=(s>=-1.e-8*np.linalg.norm(w,axis=2)).all(1)&(u>=-1.e-8)&(u<=1+1.e-8)
    return i[keep],x[keep]

def segments(face,tri):
    mask=((tri.max(1)>=face.min(0)-1e-8)&(tri.min(1)<=face.max(0)+1e-8)).all(1)
    a=tri[mask]
    b=np.broadcast_to(face[None],a.shape)
    points=defaultdict(list)
    for left,right in ((a,b),(b,a)):
        ids,xyz=intersections(left,right)
        for i,x in zip(np.flatnonzero(mask)[ids],xyz):points[int(i)].append(x)
    for i,items in points.items():
        x=np.asarray(items)
        u,v=np.unravel_index(np.linalg.norm(x[:,None]-x,axis=2).argmax(),(len(x),len(x)))
        yield i,x[u],x[v]

EPS_MM=1.e-5  # geometric reporting tolerance, 10 nanometres
def topology_tests():
    face=np.array([[0,0,0],[1,0,0],[0,1,0]],dtype=float)
    tri=np.array([[0.,.1,-1],[0.,.1,1],[1.,.1,0]])
    vertices=list(segments(face,np.stack([tri,tri+[0,0,3],tri+[1,0,0]])))
    assert len(vertices)==1
    i,a,b=vertices[0]
    assert i==0
    np.testing.assert_allclose(sorted((a.tolist(),b.tolist())),[[0.,.1,0.],[.9,.1,0.]],atol=1.e-8)

def analyse(p,meshes,kin,events):
    m=load(p/'motion.npz')
    f=load(p/'mesh.npz')['faces']
    q=unpack(p/'q120.zst')
    assert len(q)==len(m['tick'])
    result=[]
    for r in events:
        t=int(r['tick'])
        j=t-1440
        assert m['tick'][j]==t and r['phase']==m['phase'][j]
        poses=forward(kin,m['j'][j:j+1],m['gap'][j:j+1])
        tool=m['tip'][j]
        ref=poses[kin.r.flange][0]@kin.r.tool
        np.testing.assert_allclose(tool,ref,rtol=0,atol=1.e-10)
        link=r['link']
        T=np.linalg.inv(tool)@poses[link][0]
        i=int(r['face'])
        element=f[i]
        assert sorted(element.tolist())==list(map(int,r['tri'].split()))
        face=(q[j,element].astype('d')-tool[:3,3])@tool[:3,:3]*1000.
        cad=(meshes[link]@T[:3,:3].T+T[:3,3])*1000.
        parts=list(segments(face,cad))
        # Fail visibly on missing or degenerate lines rather than inferring a
        # location from one extremity or substituting an unrelated triangle.
        if not parts:raise ValueError(('no line on recorded face',p,t,link,i))
        for k,a,b in parts:
            result.append(dict(key=p.parent.name,group=p.name,grasp=int(r['grasp']),
                tick=t,phase=r['phase'],link=link,face=i,element=element,vertices=face,
                cad_index=k,cad=cad[k],a=a,b=b,gap_mm=m['gap'][j]*1000.))
    return result

def describe(row,lines):
    assert len(set((a['link'],a['face']) for a in lines))>0
    x=np.asarray([[e['a'],e['b']] for e in lines])
    assert np.isfinite(x).all()
    d=-x[:,:,2]
    # Distance of the full segment to the central plane X=0, not just its endpoints.
    u=x[:,:,0]
    nearest=np.where((u.min(1)<=0)&(u.max(1)>=0),0.,np.abs(u).min(1))
    gap=float(row['gap_mm'])
    assert all(abs(e['gap_mm']-gap)<1.e-7 for e in lines)
    right=all(e['link'].startswith('R_') for e in lines)
    assert right  # the current diagnostic uses right TCP planes only
    return dict(key=row['key'],group=row['group'],grasp=row['grasp'],tick=row['tick'],
        phase=row['phase'],bound=row['held'],gap_mm=gap,links=row['links'],
        faces=row['faces'],incident_faces=row['incident_faces'],segments=len(lines),
        min_abs_x_mm=float(nearest.min()),max_abs_x_mm=float(abs(u).max()),
        x_min_mm=u.min(),x_max_mm=u.max(),y_min_mm=x[:,:,1].min(),y_max_mm=x[:,:,1].max(),
        depth_min_mm=d.min(),depth_max_mm=d.max(),
        all_beyond_samples=int(nearest.min()>8+EPS_MM),all_outside_width=int(nearest.min()>9+EPS_MM),
        any_tip_plane=int(np.min(abs(d))<=EPS_MM),any_inner_plane=int(np.min(abs(abs(x[:,:,1])-gap*.5))<=EPS_MM))

def run(root,dest,source=None):
    topology_tests()
    source=source or dest
    info=read(source/'onset_check.json')
    for name,h in info['hashes'].items():assert sha(source/(name+'.csv'))==h
    onset=rows(source/'onsets.csv') if info['counts'].get('onsets') else []
    by_event=defaultdict(list)
    per_episode=defaultdict(list)
    if onset:
        kin=Kinematics(read(root/onset[0]['key']/onset[0]['group']/'config.json'))
        fields=defaultdict(list)
        for name,v,_ in visuals(kin.r):
            if 'gripper_link' in name:fields[name].append(v.reshape(-1,3,3))
        meshes={k:np.concatenate(v,axis=0) for k,v in fields.items()}
        for r in rows(source/'onset_faces.csv'):per_episode[r['key'],r['group']].append(r)
        for (key,g),events in per_episode.items():
            for line in analyse(root/key/g,meshes,kin,events):
                by_event[key,g,line['grasp']].append(line)
    details=[]
    for r in onset:
        event=by_event[r['key'],r['group'],int(r['grasp'])]
        assert len(set(e['face'] for e in event))==int(r['faces'])
        details.append(describe(r,event))
    assert len(details)==len(by_event)
    lines=[a for part in by_event.values() for a in part]
    dump(dest/'cross_mesh.json',lines)
    table(dest/'cross.csv',details)
    dump(dest/'cross.json',dict(source=sha(__file__),n=len(details),lines=len(lines),eps_mm=EPS_MM,
        reference=sha(source/'onset_check.json'),hashes={name:sha(dest/name) for name in ('cross.csv','cross_mesh.json')}))
    print('Located',len(lines),'triangle intersections at',len(details),'stage onsets',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--dev',action='store_true')
    dev=ap.parse_args().dev
    root=Z/('dev/gpilot' if dev else 'formal')
    dest=(root/'audit' if dev else Z/'summary')/'online'
    run(root,dest)
