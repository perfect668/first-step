"""Coverage and support are measured in world coordinates, without using rendered pixels."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull


def write(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,
        default=lambda v:v.tolist() if isinstance(v,(np.ndarray,np.generic)) else str(v))+"\n")


def envelope(points,xy):
    # Highest intersection of each vertical ray with a convex body.
    e=ConvexHull(points).equations
    z=np.full(len(xy),np.nan)
    for i in range(0,len(xy),3000):
        rays=xy[i:i+3000]
        d=-e[:,3,None]-e[:,:2]@rays.T
        a=e[:,2]>1e-10
        b=e[:,2]<-1e-10
        high=(d[a]/e[a,2,None]).min(axis=0)
        low=(d[b]/e[b,2,None]).max(axis=0)
        valid=(high>=low)&(d[~(a|b)]>=-1e-9).all(0)
        z[i:i+len(rays)]=np.where(valid,high,np.nan)
    return z


def roof(q,faces,xy):
    # Vertical ray / triangle test. Keep the highest of multiple blanket layers.
    tri=q[faces].astype(float)
    x,y=xy.T
    valid=((tri[:,:,:2].min(1)<=xy.max(0)).all(1)&(tri[:,:,:2].max(1)>=xy.min(0)).all(1))
    above=np.full(len(xy),-np.inf)
    for a,b,c in tri[valid]:
        u,v=b-a,c-a
        det=u[0]*v[1]-u[1]*v[0]
        if abs(det)<1.e-13:
            continue
        rx,ry=x-a[0],y-a[1]
        s=(rx*v[1]-ry*v[0])/det
        t=(ry*u[0]-rx*u[1])/det
        mask=(s>=-1e-9)&(t>=-1e-9)&(s+t<=1+1e-9)
        above[mask]=np.maximum(above[mask],a[2]+s[mask]*u[2]+t[mask]*v[2])
    return above


class Region:
    def __init__(self,cfg,points,lim=None):
        low,high=points.min(0),points.max(0)
        if lim is not None:
            low[0],high[0]=lim
        self.pitch=h=cfg["target"]["pitch_m"]
        grid=[np.arange(a+.5*h,b,h) for a,b in zip(low[:2],high[:2])]
        rays=np.stack(np.meshgrid(*grid),axis=-1).reshape(-1,2)
        z=envelope(points,rays)
        idx=np.isfinite(z)
        self.xy,self.z=rays[idx],z[idx]

    def check(self,q,faces):
        values=roof(q,faces,self.xy)
        return values>=self.z

    def result(self,q,faces):
        covered=self.check(q,faces)
        return dict(total=len(covered),covered=int(covered.sum()),fraction=float(covered.mean()),
                    projected_cm2=len(covered)*(100*self.pitch)**2)


def target(cfg,body):
    a=cfg['target']
    return Region(cfg,body[str(a['part'])],(a['from_x'],a['to_x']))


def cross_section(q,faces,x):
    # Intersection of the recorded triangular shell and the plane x = constant.
    a=q[faces]
    a=a[(a[:,:,0].min(1)<=x)&(a[:,:,0].max(1)>=x)]
    lines=[]
    for tri in a:
        pts=[]
        for u,v in zip(tri,tri[[1,2,0]]):
            if min(u[0],v[0])<=x<max(u[0],v[0]):
                pts.append(u[1:]+(x-u[0])/(v[0]-u[0])*(v[1:]-u[1:]))
        if len(pts)==2:
            lines.append(pts)
    return np.array(lines)
