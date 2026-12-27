"""Read-only visual diagnostics using the recorded vertices, calibrated projections and CAD rays."""
import ctypes as ct, subprocess
from functools import lru_cache
from pathlib import Path
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont
from input8 import project
from common8 import R,E
cv2.setNumThreads(1)

INK='#17293f'
MID='#405771'
MUTE='#60748a'
BG='#f4f6f8'
STROKE='#dce3eb'
TRUTH='#017969'
EST='#345ad6'
ORANGE='#b45022'
GOLD='#ffe2ac'
ICE='#eaf0ff'
PAPER='#ffffff'
OBS='#283f5d'

@lru_cache(None)
def font(sz,bold=False,lang='zh'):
    if lang=='zh':
        f='Bold' if bold else 'Regular'
        return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+f+'.ttc',sz,index=2)
    style='Bold' if bold else 'Regular'
    if lang=='mono':return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono'+('-Bold' if bold else '')+'.ttf',sz)
    return ImageFont.truetype(f'/usr/share/fonts/truetype/lato/Lato-{style}.ttf',sz)

def put(d,x,y,s,size,fill=INK,bold=False,anchor='lm',lang='zh'):
    d.text((x,y),str(s),font=font(size,bold,lang),fill=fill,anchor=anchor)
def number(d,x,y,s,size,fill=INK,bold=True,anchor='lm'):
    put(d,x,y,s,size,fill,bold,anchor,'en')

def panel(d,x,y,w,h,r=14,fill=PAPER):
    d.rounded_rectangle((x,y,x+w-1,y+h-1),r,fill=fill,outline=STROKE,width=1)

def line(d,x0,y0,x1,y1,c=STROKE,width=1):
    d.line((x0,y0,x1,y1),fill=c,width=width)

def rgb(hexcolor):return tuple(bytes.fromhex(hexcolor.lstrip('#')))

BREAKS=(0,2,5,10,20,50,100)

def heat_colors(v,linear=False):
    # Identical piecewise-linear scale across all frames, including the viewer.
    # A separate linear ramp is available for the averaged material map.
    c=np.array([[32,46,92],[43,110,174],[49,176,178],[161,212,149],[252,214,96],[246,129,61],[180,37,60]],float)
    k=np.linspace(0.,100.,len(BREAKS)) if linear else BREAKS
    return np.asarray(np.stack([np.interp(v,k,a) for a in c.T],axis=-1)+.5,dtype='u1')

def bar(im,x,y,w,h=13):
    a=heat_colors(np.linspace(0,100,w),linear=True)[None]
    im.paste(Image.fromarray(np.repeat(a,h,axis=0)),(x,y))
    p=ImageDraw.Draw(im)
    for i,t in enumerate(BREAKS):
        xx=x+i*(w-1)/(len(BREAKS)-1)
        number(p,xx,y+h+14,str(t)+('+' if t==100 else ''),16,MID,False,'mm')

def heat(im,x,y,w,h,error,mark=(),linear=False):
    v=error.reshape(61,31).T[:,::-1].astype('f')
    pixels=cv2.resize(v,(w,h),interpolation=cv2.INTER_LINEAR)
    img=heat_colors(pixels,linear=linear)
    im.paste(Image.fromarray(img),(x,y))
    p=ImageDraw.Draw(im,'RGBA')
    for a in [10,20,30,40,50]:
        c=x+w*(a+.5)/61
        line(p,c,y,c,y+h-1,(255,255,255,26))
    for b in [10,20]:
        c=y+h*(b+.5)/31
        line(p,x,c,x+w-1,c,(255,255,255,26))
    if len(mark):
        mx=np.mean([v//31 for v in mark])
        my=np.mean([v%31 for v in mark])
        cx,cy=x+w*(60.5-mx)/61,y+h*(my+.5)/31
        p.ellipse((cx-11,cy-11,cx+11,cy+11),outline=INK,width=5)
        p.ellipse((cx-10,cy-10,cx+10,cy+10),outline='white',width=3)

def grids(x):
    b=x.reshape(61,31,2)
    grid=[np.ascontiguousarray(k) for v in (b,b.transpose(1,0,2)) for k in v]
    edges=[np.ascontiguousarray(k) for k in (b[0],b[-1],b[:,0],b[:,-1])]
    return grid,edges

def overlay(frame,xyz,cal,est,w=592,h=333):
    # Same fixed display window for the two views. Full-resolution projection
    # is independent of the 392 px crop used by the visual network.
    u,v,d,e=352,240,1216,684
    rgb0=frame[v:v+e,u:u+d]
    bgr=np.ascontiguousarray(rgb0)
    xy,z=project(xyz,cal['K'],np.linalg.inv(cal['T_bed_optical']))
    pts=np.rint((xy-[u,v])*8).astype('i')
    g,b=grids(pts)
    c=(63,100,255) if est else (0,156,130)
    dark=(21,48,139) if est else (6,86,81)
    old=bgr.copy()
    cv2.polylines(bgr,g,False,dark,3,cv2.LINE_AA,shift=3)
    bgr=cv2.addWeighted(old,.37,bgr,.63,0)
    cv2.polylines(bgr,g,False,(154,207,255) if est else (111,255,216),1,cv2.LINE_AA,shift=3)
    cv2.polylines(bgr,b,False,(251,253,255),7,cv2.LINE_AA,shift=3)
    cv2.polylines(bgr,b,False,c,4,cv2.LINE_AA,shift=3)
    return Image.fromarray(cv2.resize(bgr,(w,h),interpolation=cv2.INTER_AREA))

@lru_cache(None)
def render_fn():
    so=R/'surface8.so'
    if not so.exists() or so.stat().st_mtime<(E/'surface8.cc').stat().st_mtime:
        import tempfile
        with tempfile.TemporaryDirectory(dir=str(R)) as tmp:
            path=Path(tmp)/'render.so'
            subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',E/'surface8.cc','-o',path],check=True)
            path.replace(so)
    fn=ct.CDLL(str(so)).render8
    p,i,f=ct.c_void_p,ct.c_int,ct.c_double
    fn.argtypes=[p,p,i,p,p,p,i,i,f,f,i,p]
    fn.restype=None
    return fn

@lru_cache(None)
def backdrop(w,h,s=2):
    # Eye above the far bed side. The foot is always on screen left.
    a,e=.28,.40
    right=np.array([-np.cos(a),np.sin(a),0])
    eye=np.array([np.sin(a)*np.cos(e),np.cos(a)*np.cos(e),np.sin(e)])
    basis=np.array([right,np.cross(eye,right),eye],dtype='d')
    factor=min(w/2.18,h/1.15)*s
    centre=np.array([.06,0,.945])
    origin=np.array([w*.5*s,h*.373*s,0])
    mul=np.array([factor,-factor,1])
    def xy(v):return tuple(np.rint(((np.asarray(v)-centre)@basis.T*mul+origin)[:2]).astype(int))
    image=np.full((h*s,w*s,3),[247,249,251],'u1')
    for k in range(11):
        x=-.92+k*.2
        cv2.line(image,xy([x,-.48,.765]),xy([x,.48,.765]),(214,222,231),1,cv2.LINE_AA)
    for k in range(7):
        y=-.48+k*.16
        cv2.line(image,xy([-.92,y,.765]),xy([1.08,y,.765]),(213,221,231),1,cv2.LINE_AA)
    # A faint physical reference showing the bed surface, never the GT shape.
    return basis,factor,centre,origin,mul,image.astype('d')

def surface(q,f,est,w=592,h=316):
    aa=2
    axes,scale,centre,origin,mul,base=backdrop(w,h,aa)
    img=base.copy()
    p=np.ascontiguousarray(q,'d')
    tri=np.ascontiguousarray(f,'i')
    assert p.shape==(1891,3) and tri.shape==(3600,3)
    xy=np.ascontiguousarray((p-centre)@axes.T*mul+origin)
    depth=np.full(img.shape[:2],-100.,'d')
    render_fn()(p.ctypes.data,tri.ctypes.data,len(f),xy.ctypes.data,img.ctypes.data,axes.ctypes.data,
                w*aa,h*aa,scale,aa,int(est),depth.ctypes.data)
    img=img.astype('u1')
    alpha=(depth>-90).astype('u1')
    border=(cv2.dilate(alpha,np.ones((3,3),'u1'))>alpha)
    img[border]=[44,64,115] if est else [20,91,84]
    page=Image.fromarray(cv2.resize(img,(w,h),interpolation=cv2.INTER_AREA))
    d=ImageDraw.Draw(page)
    left,bottom=21,h-14
    width=round(.20*scale/aa)
    line(d,left,bottom,left+width,bottom,MID,2)
    for xx in (left,left+width):line(d,xx,bottom-4,xx,bottom+4,MID,2)
    number(d,left+width+10,bottom,'20 cm',16,MID)
    return page
