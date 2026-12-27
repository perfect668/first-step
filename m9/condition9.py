"""The same deterministic geometric preconditioner for both RGB groups."""
from functools import lru_cache
import ctypes as ct
import os
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from geometry import load_scene
from common9 import Z, nominal

@lru_cache(maxsize=1)
def prepare():
    cfg,m=nominal()
    f=np.ascontiguousarray(m['faces'],np.int32)
    ij=np.ascontiguousarray(np.unique(np.sort(np.r_[f[:,:2],f[:,1:],f[:,::2]],1),axis=0),'i4')
    p=m['rest'].astype('d')
    d=np.linalg.norm(p[ij[:,0]]-p[ij[:,1]],axis=1)
    bed,body,_=load_scene(cfg)
    parts=list({**bed,**body}.values())
    equations=[np.unique(np.round(ConvexHull(x).equations,13),axis=0) for x in parts]
    boxes=np.ascontiguousarray([[x.min(0),x.max(0)] for x in parts],'d')
    starts=np.array([0,*np.cumsum(list(map(len,equations)))],'i4')
    eq=np.ascontiguousarray(np.vstack(equations),'d')
    lib=ct.CDLL(str(Z/'lib/separate9.so'))
    lib.fit9.argtypes=[ct.c_int]*4+[ct.c_void_p]*10
    lib.fit9.restype=None
    lib.crossings9.argtypes=[ct.c_int]+[ct.c_void_p]*3
    lib.crossings9.restype=ct.c_int
    return lib,f,ij,d,boxes,starts,eq

def crossings(q):
    lib,f,*_=prepare()
    x=np.ascontiguousarray(q,'d')
    locked=np.zeros(len(q),'i4')
    return lib.crossings9(len(f),f.ctypes.data,x.ctypes.data,locked.ctypes.data)

def condition(q,grip,mesh):
    lib,f,ij,d,boxes,starts,eq=prepare()
    assert q.shape==(1891,3) and np.isfinite(q).all() and np.array_equal(f,mesh['faces'])
    p=np.array(q,'d',order='C',copy=True)
    locked=np.zeros(len(q),'i4')
    if len(grip.ids):
        locked[grip.ids]=1
        p[grip.ids]=grip.target()
    # Only extreme strain and near-contact. The 4 mm shell has two
    # 2 mm half-thicknesses in self-contact. Add 0.1 mm clearance.
    params=np.array([.50,1.50,.0021,.0041],'d')
    trace=np.zeros((12,3),'i4')
    lib.fit9(len(f),len(ij),len(boxes),len(trace),*[x.ctypes.data for x in
             (f,ij,d,p,locked,boxes,starts,eq,params,trace)])
    a=np.ascontiguousarray(p,'f')
    delta=np.linalg.norm(a-q,axis=1)*1000
    return a,dict(changed=int((delta>0.).sum()),mean_mm=float(delta.mean()),
        p95_mm=float(np.quantile(delta,.95)),max_mm=float(delta.max()),projection_counts=trace.sum(0),
        residual_crossings=crossings(a))
