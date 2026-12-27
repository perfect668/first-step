"""CPU image augmentations with an independently reproducible random draw per sample."""
import math
import cv2
import numpy as np
from input8 import SIZE
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
AX=np.linspace(-1.,1.,SIZE,dtype='f4')

def augment(im,centre,rng):
    # Colour jitter in float32 HSV (H in degrees, S and V in [0,1]).
    b,c,s=rng.uniform(.6,1.4,size=3)
    h=rng.uniform(-36.,36.)
    x=im.astype('f')*(1/255.)
    avg=cv2.mean(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY))[0]
    x=np.clip(x*float(b*c)+float(avg*b*(1.-c)),0.,1.)
    u=cv2.cvtColor(x,cv2.COLOR_RGB2HSV)
    u[:,:,0]+=h
    u[:,:,0]%=360.
    u[:,:,1]=np.minimum(1.,u[:,:,1]*s)
    x=cv2.cvtColor(u,cv2.COLOR_HSV2RGB)
    grey=rng.random()<.2
    sigma=rng.uniform(.1,2.)
    if grey:x=cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)
    x=cv2.GaussianBlur(x,(5,5),sigma)
    if grey:x=cv2.cvtColor(x,cv2.COLOR_GRAY2RGB)
    lit=rng.random()<.6
    if lit:
        theta=rng.uniform(0,2*math.pi)
        a,b=math.cos(theta),math.sin(theta)
        grad=AX[None,:]*a+AX[:,None]*b
        scale=rng.uniform(.15,.40)/(abs(a)+abs(b))
        for k in range(3):x[:,:,k]*=(1.+grad*scale)
    erase=rng.random()<.3
    if erase:
        area=rng.uniform(.02,.15)*SIZE*SIZE
        aspect=np.exp(rng.uniform(-math.log(3),math.log(3)))
        dx,dy=int(round(math.sqrt(area*aspect))),int(round(math.sqrt(area/aspect)))
        i=rng.integers(0,SIZE-dx+1)
        j=rng.integers(0,SIZE-dy+1)
        x[j:j+dy,i:i+dx]=rng.random(3)
    hidden=rng.random()<.7
    invalid=np.zeros(784,np.bool_)
    masked=False
    if hidden:
        w=rng.uniform(25,55)
        aspect=rng.uniform(.7,1.5)
        half=np.array([w*math.sqrt(aspect),w/math.sqrt(aspect)])
        corners=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*half
        xy=centre+rng.uniform(-10,10,size=2)
        box=np.rint(corners+xy+rng.uniform(-12,12,size=(4,2))).astype('i')
        stencil=np.zeros((SIZE,SIZE),np.uint8)
        cv2.fillPoly(stencil,[box],1)
        fill=float(rng.uniform(0,.05))
        cv2.fillPoly(x,[box],(fill,fill,fill))
        masked=rng.random()<.8
        if masked:
            invalid=(stencil.reshape(28,14,28,14).sum((1,3))>.3*196).reshape(-1)
    flag=np.array([grey,lit,erase,hidden,masked,invalid.any(),invalid.sum()],dtype=np.int32)
    return np.clip(x*255.+.5,0,255).astype('u1'),invalid,flag

def preview(rgb,centre,dest,seed):
    imgs=[]
    for i in range(6):
        x,bad,info=augment(rgb,centre,np.random.default_rng(seed+i))
        for k in np.flatnonzero(bad):
            j,l=divmod(int(k),28)
            cv2.rectangle(x,(l*14,j*14),(l*14+13,j*14+13),(119,190,255),1)
        imgs.append(x)
    page=np.vstack([np.hstack(imgs[:3]),np.hstack(imgs[3:])])
    assert cv2.imwrite(str(dest),page[:,:,::-1])
