"""Continuous estimates in metres. Remove new crossings, reversals and severe strain."""
from functools import lru_cache
import ctypes as ct
import numpy as np
from common9 import nominal,Z

@lru_cache(1)
def init():
    _,mesh=nominal()
    f=np.ascontiguousarray(mesh['faces'],'i4')
    rest=np.ascontiguousarray(mesh['rest'],'d')
    lib=ct.CDLL(str(Z/'lib/guard93.so'))
    lib.protect93.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*6
    lib.protect93.restype=ct.c_int
    return lib,f,rest

def limit(q0,q):
    lib,f,rest=init()
    assert q0.shape==q.shape==rest.shape and q.dtype==q0.dtype==np.float32
    before=np.ascontiguousarray(q0,'d')
    after=np.ascontiguousarray(q,'d')
    trace=np.zeros((10,3),'i4')
    scale=np.ones(len(q),'d')
    n=lib.protect93(len(q),len(f),*[x.ctypes.data for x in (f,rest,before,after,trace,scale)])
    info=dict(passes=n,corrected=int((scale<1.).sum()),cancelled=int((scale==0.).sum()),
              conflicts=trace.sum(0),initial=trace[0])
    return after.astype('f'),scale,info
