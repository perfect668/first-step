"""No trajectory, simulator, PyTorch or M7 dependency."""
import numpy as np

SIZE = 392
N = 1891
def project(xyz, K, T_optical_bed):
    t = np.asarray(T_optical_bed)
    p = xyz@t[:3,:3].T+t[:3,3]
    h = p@np.asarray(K).T
    return h[...,:2]/h[...,2:], p[...,2]

def affine(roi):
    u,v,d = roi
    f = SIZE/d
    return np.array([[f,0,(.5-u)*f-.5],[0,f,(.5-v)*f-.5],[0,0,1.]])

def image392(rgb,cal):
    import cv2
    if list(rgb.shape)!=[cal['height'],cal['width'],3] or rgb.dtype!=np.uint8:
        raise ValueError('Expected an RGB8 frame matching the calibration dimensions')
    x,y,d=cal['roi']
    h,w=rgb.shape[:2]
    l,t,r,b=max(0,x),max(0,y),min(w,x+d),min(h,y+d)
    cut=rgb[t:b,l:r]
    if x<l or y<t or r<x+d or b<y+d:
        cut=cv2.copyMakeBorder(cut,t-y,y+d-b,l-x,x+d-r,cv2.BORDER_CONSTANT,value=(124,116,104))
    assert cut.shape[:2]==(d,d)
    return cv2.resize(cut,(SIZE,SIZE),interpolation=cv2.INTER_AREA)

def calibration(K,T,width,height,roi,version):
    K,T=np.asarray(K),np.asarray(T)
    A=affine(roi)
    return dict(version=version,width=width,height=height,roi=[int(v) for v in roi],
        T_bed_optical=T.tolist(),K=K.tolist(),A=A.tolist(),K392=(A@K).tolist(),
        distortion='none',pixel_center='integer',optical_axes='right, down, forward',unit='m')
