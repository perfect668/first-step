"""Pixel centres, Z depth and rigid registration in metres. NumPy only."""
import numpy as np


def pose(t):
    t = np.array(t,dtype=float)
    assert t.shape==(4,4) and np.isfinite(t).all()
    np.testing.assert_allclose(t[3],[0,0,0,1],atol=1.e-10)
    np.testing.assert_allclose(t[:3,:3]@t[:3,:3].T,np.eye(3),atol=1.e-7)
    assert np.linalg.det(t[:3,:3])>0
    return t


def intrinsics(o):
    return np.array([[o['fx'],0,o['cx']],[0,o['fy'],o['cy']],[0,0,1.]],float)


def distortion(x,y,op):
    arr = op['distortion']['coefficients']
    if not any(arr):
        return x,y
    k1,k2,p1,p2,k3,k4,k5,k6 = list(arr)+[0.]*(8-len(arr))
    r = x*x+y*y
    a = (1+r*(k1+r*(k2+r*k3)))/(1+r*(k4+r*(k5+r*k6)))
    return x*a+2*p1*x*y+p2*(r+2*x*x),y*a+p1*(r+2*y*y)+2*p2*x*y


def rays(u,v,op):
    u0,v0 = (u-op['cx'])/op['fx'],(v-op['cy'])/op['fy']
    x,y = u0,v0
    if any(op['distortion']['coefficients']):
        for _ in range(22):
            a,b = distortion(x,y,op)
            x,y = x+u0-a,y+v0-b
        a,b = distortion(x,y,op)
        if np.max(np.maximum(abs(a-u0),abs(b-v0)))>1.e-4:
            raise ValueError('Distortion inversion diverged. Check the profile and coefficients.')
    return x,y


def pixels(xyz,op):
    z = xyz[...,2]
    x,y = distortion(xyz[...,0]/z,xyz[...,1]/z,op)
    return np.stack((op['fx']*x+op['cx'],op['fy']*y+op['cy']),axis=-1)


def transform(T,xyz):
    return xyz@T[:3,:3].T+T[:3,3]


def register(depth,device):
    """Forward-splat valid depth centres into the RGB pinhole, keeping nearest RGB-Z.
    Do not fill disocclusions or replace the source sensor grid.
    """
    d,c = device['depth'],device['rgb']
    assert depth.shape==(d['height'],d['width']) and depth.dtype==np.uint16
    T = pose(device['stereo']['T_rgb_depth'])
    v,u = np.nonzero(depth!=d['invalid'])
    z = depth[v,u].astype('f8')*d['unit_m']
    x,y = rays(u,v,d)
    xyz = transform(T,np.c_[x*z,y*z,z])
    xyz = xyz[xyz[:,2]>0]
    z = xyz[:,2]
    u,v = np.rint(pixels(xyz,c)).astype(int).T
    w,h = c['width'],c['height']
    ok = (u>=0)&(u<w)&(v>=0)&(v<h)
    out = np.full((h,w),np.inf,'f4')
    np.minimum.at(out,(v[ok],u[ok]),z[ok])
    out[~np.isfinite(out)] = np.nan
    return out
