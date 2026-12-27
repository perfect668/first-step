"""Single M9.2 switch. Only estimate the near-edge frame in first_pick.

The six consecutive edge nodes are symmetric about the queried segment.
Two 3D least-squares lines on a 6 x 2 material-coordinate stencil allow
the inward direction to vary along a twisted edge. Evaluate the inward
vector at the same first node as M5. No measurement from another frame.
"""
from contextlib import contextmanager
import numpy as np

STEP=31
S=np.arange(-2,4,dtype=float)-.5
S.setflags(write=False)

def stitch(i):
    row,col=divmod(int(i),STEP)
    if col or row<2 or row+3>=61:return None
    return i+np.arange(-2,4)[:,None]*STEP+np.arange(2)[None,:]

def stripfit(a):
    # argmin sum_s,j ||a[s,j] - (p + s*t + j*u + j*(s+.5)*w)||^2.
    # Equivalently, regress a separate line on each strip (j = 0,1).
    a=np.asarray(a,dtype=np.float64)
    assert a.shape==(6,2,3) and np.isfinite(a).all()
    mid=a.mean(axis=0)
    slope=np.einsum('i,ijk->jk',S,a)/(S@S)
    p,t=mid[0],slope[0]
    u=(mid[1]-mid[0])-.5*(slope[1]-slope[0])
    if np.linalg.norm(t)<1e-10 or np.linalg.norm(np.cross(t,u))<1e-12:return None
    return p,t,u

def projected(q,i):
    idx=stitch(i)
    if idx is None:return q
    fit=stripfit(q[idx])
    if fit is None:return q
    p,t,u=fit
    # Only the legacy row builder sees these three virtual points.
    # Its thresholds, pitch, scoring and sorting stay in m5/policy.py.
    proxy=np.array(q,dtype=np.float64,copy=True)
    proxy[i]=p-.5*t
    proxy[i+STEP]=p+.5*t
    proxy[i+1]=p-.5*t+u
    return proxy

def fitted(q,mesh,target,edge=True,tracked=None):
    from policy import near_plan
    original=_stock or near_plan
    if not edge:return original(q,mesh,target,edge,tracked)
    rows=[]
    for i in mesh['near'][1:-1]:
        if tracked is not None and i!=tracked:continue
        item={'near':(i-STEP,i,i+STEP)}
        rows.extend(original(projected(q,int(i)),item,target,edge,tracked))
    return sorted(rows,key=lambda r:r['cost'])

_stock=None
@contextmanager
def select(active):
    """Process-local switch. All existing policy code remains byte-identical."""
    import policy
    global _stock
    assert _stock is None
    if not active:
        yield
        return
    _stock=policy.near_plan
    policy.near_plan=fitted
    try:yield
    finally:
        policy.near_plan=_stock
        _stock=None

def fit_worker(pipe,visual,refine,noise_seed,output,audit):
    # A fresh spawned process imports the original drive function.
    from control9 import drive
    assert visual and not refine and drive is not fit_worker
    with select(True):drive(pipe,visual,refine,noise_seed,output,audit)

@contextmanager
def controller(active):
    import control9
    original=control9.drive
    if active:control9.drive=fit_worker
    try:yield
    finally:control9.drive=original
