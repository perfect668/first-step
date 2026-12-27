"""Offline 120 Hz collision inspection. Uses M5's reported blanket triangle, never the policy."""
import json,sys,math,csv
from pathlib import Path
import numpy as np

def segment(tri,x,y):
    # Segment-plane intersection followed by a barycentric containment test.
    a,b,c=tri
    ab=b-a;ac=c-a
    d=y-x
    m=np.column_stack((ab,ac,-d))
    if abs(np.linalg.det(m))<1.e-14:return
    u,v,t=np.linalg.solve(m,x-a)
    if min(u,v,1-u-v,t,1-t)>=-1.e-9:return x+t*d

def intersect(a,b):
    pts=[]
    for u,v in [(a,b),(b,a)]:
        for i in range(3):
            x=segment(u,v[i],v[i-1])
            if x is not None:pts.append(x)
    if not pts:return None
    p=np.array(pts)
    d=np.linalg.norm(p[:,None]-p[None],axis=2)
    i,j=np.unravel_index(d.argmax(),d.shape)
    return p[[i,j]]

def section(tris,x):
    cut=[]
    for tri in tris[(tris[:,:,0].min(1)<=x)&(tris[:,:,0].max(1)>x)]:
        pts=[]
        for i in range(3):
            a,b=tri[i-1],tri[i]
            if (a[0]<=x)!=(b[0]<=x):
                w=a+(b-a)*((x-a[0])/(b[0]-a[0]))
                pts.append([-w[2],w[1]])
        if len(pts)==2:cut.append(pts)
    return np.array(cut)

def world(x,T):return x@T[:3,:3].T+T[:3,3]
def local(x,T):return 1000*((x-T[:3,3])@T[:3,:3])

def extract():
    from common9 import Z,load,read,sha,dump,table
    from clock7 import unpack
    from motion import Kinematics
    from audit import meshes,forward
    p=Z/'normal/m9_10/B'
    dst=Z/'contact'
    dst.mkdir(parents=True,exist_ok=True)
    cfg=read(p/'config.json')
    hit=load(p/'intersections.npz')
    trace=load(p/'motion.npz')
    mesh=load(p/'mesh.npz')
    positions=unpack(p/'q120.zst')
    kin=Kinematics(cfg)
    links,_,_,parts=meshes(cfg,kin,True)
    a,b=np.where(hit['first_face']>=0)
    h=forward(kin,trace['j'][a],trace['gap'][a])
    assert len(a)==11 and len(set(a))==11
    assert read(p/'result.json')['reasons']==['robot surface intersection']
    records=[];items=[]
    for n0,(i,j) in enumerate(zip(a,b)):
        tick=int(hit['tick'][i])
        assert tick==trace['tick'][i]
        tip=trace['tip'][i]
        link,what=hit['pairs'][j]
        assert what=='shell'
        triangle=int(hit['first_face'][i,j])
        cloth=local(positions[i][mesh['faces']],tip)
        finger=local(world(parts[links.index(link)],h[link][n0]),tip)
        face=cloth[triangle]
        mask=(finger.max(1)>=face.min(0)-1.e-7).all(1)&(finger.min(1)<=face.max(0)+1.e-7).all(1)
        results=[]
        for ix in np.flatnonzero(mask):
            s=intersect(face,finger[ix])
            if s is not None:results.append((np.linalg.norm(s[1]-s[0]),int(ix),s))
        assert results,(tick,link,triangle)
        length,ix,seg=max(results,key=lambda r:r[0])
        assert length>1.e-6
        center=seg.mean(0)
        entry=dict(tick=tick,phase=str(trace['phase'][i]),link=str(link),shell_face=triangle,link_face=ix,
                   hits_on_this_face=len(results),segment_mm=float(length),slice_x_mm=float(center[0]),
                   depth_mm=-float(center[2]),normal_mm=float(center[1]),gap_mm=1000.*float(trace['gap'][i]))
        records.append(entry)
        items.append(dict(record=entry,tip=tip,link_vertices=finger[ix],cloth_vertices=face,
                  contact_line=seg,cloth_slice=section(cloth,center[0]),link_slice=section(finger,center[0]),
                  cloth_ids=mesh['faces'][triangle],midpoint_bed_m=world(center*.001,tip)))
        print(tick,link,triangle,*[round(x,5) for x in (*center,length)],flush=True)
    table(dst/'contact.csv',records)
    dump(dst/'contact.json',dict(case='normal/m9_10/B',receipt=sha(p/'complete.json'),
          source=sha(p/'intersections.npz'),q=sha(p/'q120.zst'),motion=sha(p/'motion.npz'),
          coordinates='jaw frame mm unless noted',samples=items))
    return items,dst

def validate(folder):
    data=json.loads((folder/'contact.json').read_text(encoding='utf-8'))
    rows=list(csv.DictReader((folder/'contact.csv').read_text(encoding='utf-8').splitlines()))
    assert len(rows)==len(data['samples'])==11
    for row,d in zip(rows,data['samples']):
        assert all(row[k]==str(v) for k,v in d['record'].items())
        a,b=map(np.array,[d['cloth_vertices'],d['link_vertices']])
        u=intersect(a,b)
        assert u is not None and (np.allclose(u,d['contact_line']) or np.allclose(u[::-1],d['contact_line']))
        assert abs(np.linalg.norm(u[1]-u[0])-float(row['segment_mm']))<1.e-8
        center=u.mean(0)
        assert np.allclose(world(center*.001,np.array(d['tip'])),d['midpoint_bed_m'],atol=1.e-9,rtol=0)
        # Independent evidence for the graphic. Both cross-sectional polylines
        # must contain the indicated common point.
        for k in ('link_slice','cloth_slice'):
            lines=np.asarray(d[k]);v=lines[:,1]-lines[:,0]
            target=np.array([-center[2],center[1]])
            ratio=np.sum((target-lines[:,0])*v,axis=-1)/np.maximum(1.e-22,np.sum(v*v,axis=-1))
            delta=lines[:,0]+np.clip(ratio,0,1)[:,None]*v-target
            assert np.linalg.norm(delta,axis=1).min()<1.e-7,(row,k)
    return data

if __name__=='__main__':
    if len(sys.argv)==1:
        items,root=extract()
        validate(root)
    else:
        checked=validate(Path(sys.argv[1]))
        print('Verified contact segments',len(checked['samples']))
