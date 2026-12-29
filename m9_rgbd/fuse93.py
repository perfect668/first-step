"""Image-only RGB-D residuals on fixed material coordinates, in bed metres.
No execution interfaces. One common solver is used with channel masks.
"""
import ctypes as ct
from pathlib import Path
from functools import lru_cache
import time
import numpy as np
from common9 import Z,read,digest
from rig93 import TR,TD,HR,HD,validate,restrict
ROOT=Path(__file__).resolve().parent
SETTINGS=read(ROOT/'config.json')
KEYS=('prior','bend','length','strip','colour','depth_jump','coherence','interior')
def weights(opts=None):
    p=SETTINGS['weights'] if opts is None else dict(SETTINGS['weights'],**opts)
    assert set(p)==set(KEYS)
    return np.asarray([p[k] for k in KEYS],'d')

def perimeter():
    # Counterclockwise ring. Two inward nodes belong to the first adjoining strip.
    data=[]
    for a,b,stride,inward in ((0,1860,31,1),(1860,1890,1,-31),(1890,30,-31,-1),(30,0,-1,31)):
        for i in range(a,b,stride):data.append([i,i+stride,i+inward,i+stride+inward])
    e=np.array(data,'i4')
    assert e.shape==(180,4) and (e[:,1]==np.roll(e[:,0],-1)).all()
    return e
EDGES=perimeter()

@lru_cache(1)
def library():
    lib=ct.CDLL(str(Z/'lib/surface93.so'))
    for fn in [lib.extract93,lib.solve93]:
        fn.argtypes=[ct.c_void_p]*9
        fn.restype=ct.c_int
    return lib

def args(*arrays):
    assert all(x is None or x.flags.c_contiguous for x in arrays)
    return [x.ctypes.data if x is not None else None for x in arrays]

def geometry(view):
    h,w=view['raw'].shape[:2]
    k=view['K']
    return [w,h,k[0,0],k[1,1],k[0,2],k[1,2],*view['T'][:3,:4].ravel()]

def allocate():
    return [np.zeros(s,'d') for s in ((2,1891,9),(2,180,9),(2,180,40,8),(2,180,40,8))]

def features(q0,packet,unfiltered=False):
    views=packet['views']
    xyz=np.ascontiguousarray(q0,'d')*1000
    assert xyz.shape==(1891,3) and np.isfinite(xyz).all()
    data=allocate()
    for i,(rgb,z) in enumerate(((TR,TD),(HR,HD))):
        if rgb not in views:continue
        c=views[rgb]
        d=views.get(z)
        if d is not None:
            rot=c['T'][:3,:3].T
            assert np.max(np.abs(rot@d['T'][:3,:3]-np.eye(3)))<1.e-7
            assert np.max(np.abs((rot@(d['T'][:3,3]-c['T'][:3,3]))[1:]))<1e-8
        cal=np.array([geometry(c),geometry(d or c)],'d')
        assert library().extract93(*args(xyz,EDGES,cal,c['raw'],None if d is None else d['raw'],*(x[i] for x in data)))==0
    if unfiltered:
        assert packet['mode']=='VB'
        _,rgb_only=features(q0,restrict(packet,'V0'))
        data.append(rgb_only[2][0])
    return xyz,data

def masked(data,mode):
    if mode=='VB':return data[:4]
    assert mode in ('VH','VT')
    result=[]
    for k,a in enumerate(data[:4]):
        if mode=='VH' and k==2:
            x=a.copy()
            x[0]=data[4]
            result.append(x)
            continue
        x=np.zeros_like(a)
        i=int(mode=='VH')
        x[i]=a[i]
        result.append(x)
    return result

def reconcile(xyz,data,params=None):
    result=np.empty_like(xyz)
    diag=np.zeros((1891,6),'d')
    w=weights() if params is None else params
    assert w.dtype==np.float64 and w.shape==(8,) and w[0]>0.
    flips=library().solve93(*args(xyz,EDGES,*data,w,result,diag))
    if not np.isfinite(result).all():raise FloatingPointError('invalid image geometry')
    if not diag[:,:4].any():result[:]=xyz
    return (result*.001).astype('f'),diag.astype('f'),flips

def report(q,diag,flips,data):
    surf,edge,rgb,dep=data
    masks=(diag[:,:4]>0)
    return dict(n_plane=masks[:,:2].sum(0),n_colour=masks[:,2:].sum(0),
        n_step=(dep[...,5]>0).sum((1,2)),n_boundary_plane=(edge[...,4]>0).sum(1),
        n_colour_samples=(rgb[...,5]>0).sum((1,2)),n_conflict=int(diag[:,4].sum()),
        rejected_contours=int(diag[:,5].sum()),plane_reasons=np.stack([
             np.bincount(np.r_[surf[i,:,7],edge[i,:,7]].astype(int),minlength=9)[1:] for i in range(2)]),
        unsupported=int((~masks.any(axis=1)).sum()),fallback=not bool(masks.any()),
        attenuated=flips,mesh=digest(q))

def iterate(q0,p,mode,start=None,params=None,passes=None):
    from constraints93 import limit
    assert mode!='V0' and p['mode']==mode
    q=q0
    hist=[]
    for j in range(passes or SETTINGS['passes']):
        xyz,data=start if j==0 and start is not None else features(q,p)
        new,d,flips=reconcile(xyz,data,params)
        current=report(new,d,flips,data)
        if current['fallback']:
            if not j:
                current['no_evidence']=True
                return q0,np.zeros_like(d),current
            break
        q,scale,guard=limit(q0,new)
        d[:,:4]*=scale[:,None]
        current.update(guard=guard,mesh=digest(q),fallback=guard['passes']<0,no_evidence=False)
        prev_d=d
        hist.append(current)
        if current['fallback']:break
    diag=prev_d
    info=dict(hist[-1],rounds=len(hist),previous=hist[:-1])
    return q,diag,info

def fuse(q0,p,mode,passes=None):
    validate(p,mode,p['tick'])
    if mode=='V0':
        return q0,np.zeros((1891,6),'f'),dict(disabled=True)
    return iterate(q0,p,mode,passes=passes)

def all_modes(q0,p,check=False,params=None):
    validate(p,'VB',p['tick'])
    xyz,all_data=features(q0,p,True)
    yield 'V0',q0,np.zeros((1891,6),'f'),dict(disabled=True)
    for mode in ('VT','VH','VB'):
        data=masked(all_data,mode)
        view=restrict(p,mode)
        fused,diag,info=iterate(q0,view,mode,(xyz,data),params)
        if check:
            x2,d2=features(q0,view)
            for left,right in zip(data,d2):np.testing.assert_array_equal(left,right)
            f2,b2,_=iterate(q0,view,mode,params=params)
            np.testing.assert_array_equal(fused,f2)
            np.testing.assert_array_equal(diag,b2)
        yield mode,fused,diag,info
