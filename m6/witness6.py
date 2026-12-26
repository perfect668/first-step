"""Recheck each positive full-rate surface test with an independent segment/triangle solve."""
from pathlib import Path
import sys
import numpy as np
from audit import meshes,forward
from motion import Kinematics
from lock6 import read
from paired import NAMES


def crossing(a,b):
    # Test each of the six directed edges. Return barycentric coordinates
    # of one strict crossing on both faces, in the same world frame.
    for x,y,rev in [(a,b,False),(b,a,True)]:
        for j in range(3):
            p,q = x[:,j],x[:,(j+1)%3]
            m = np.stack([q-p,y[:,0]-y[:,1],y[:,0]-y[:,2]],axis=-1)
            ids = np.flatnonzero(abs(np.linalg.det(m))>1.e-19)
            if not len(ids):
                continue
            t,u,v = np.linalg.solve(m[ids],(y[ids,0]-p[ids])[...,None])[...,0].T
            margin = np.minimum.reduce([t,1-t,u,v,1-u-v])
            i = int(margin.argmax())
            if margin[i]<=1.e-10:
                continue
            wx = np.zeros(3)
            wx[j],wx[(j+1)%3] = 1-t[i],t[i]
            wy = np.array([1-u[i]-v[i],u[i],v[i]])
            return ids[i],(wy,wx) if rev else (wx,wy)
    return None


def inspect(src,dst):
    z = np.load(src/'intersections.npz')
    ta,pidx = np.where(z['first_face']>=0)
    if not len(ta):
        return
    cfg = read(src/'config.json')
    kin = Kinematics(cfg)
    links,names,pairs,cad = meshes(cfg,kin)
    np.testing.assert_array_equal(np.array(names)[np.array(pairs)],z['pairs'])
    raw = np.load(src/'raw.npz')
    poses = forward(kin,raw['j'][ta],raw['gap'][ta])
    cloth = None
    f = np.load(src/'mesh.npz')['faces']
    def world(k,i,tri):
        if names[k] in poses:
            m = poses[names[k]][i]
            return tri@m[:3,:3].T+m[:3,3]
        return tri
    faces = z['first_face'][ta,pidx]
    records = []
    for i,(frame,pair,face) in enumerate(zip(ta,pidx,faces)):
        x,y = pairs[pair]
        a = world(x,i,cad[x].astype(float))
        if names[y]=='shell':
            if cloth is None:
                cloth = raw['q']
            b = cloth[frame,f[face]].astype(float)
        else:
            b = world(y,i,cad[y][face].astype(float))
        candidate = np.flatnonzero(((a.max(1)>=b.min(0))&(a.min(1)<=b.max(0))).all(1))
        r = crossing(a[candidate],np.broadcast_to(b,(len(candidate),3,3)))
        if r is None:
            # Grazing or coplanar SAT contacts stay failures under the original criterion.
            records.append((-1,np.full((2,3,3),np.nan),np.full((2,3),np.nan)))
            continue
        ix,weights = r
        number = candidate[ix]
        points = np.stack((a[number],b))
        np.testing.assert_allclose(weights[0]@points[0],weights[1]@points[1],atol=1.e-11,rtol=0)
        records.append((number,points,weights))
    first,triangles,weights = map(np.stack,zip(*records))
    dst.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dst/'witness.npz',tick=z['tick'][ta],pair=pidx,face0=first,face1=faces,
                        vertices=triangles,barycentric=weights)
    print(src.parent.name,src.name,'strict edge crossings',int((first>=0).sum()),'of',len(ta),flush=True)


if __name__=='__main__':
    root = Path(sys.argv[1])
    for name in NAMES.values():
        for side in 'AB':
            inspect(root/name/side,root/'diagnostics'/name/side)
