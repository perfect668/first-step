"""Multi-view playback of measured poses, with the M4 two-sided rasterizer."""
import numpy as np
from PIL import Image,ImageDraw
from render import Room,View,ortho,flat,blanket,mesh
from replay import box
from motion import Kinematics
from audit import forward
from scipy.ndimage import binary_dilation, binary_erosion

MAIN = dict(eye=[4.28,1.56,4.23],center=[-.06,-.25,.83],span=3.08)
TOP = dict(eye=[0.,0.,1.],center=[-.115,0.,.85],span=2.34)
DETAIL = dict(eye=[-1.,-.33,.68],span=.305)
COVER = (33,93,178)
OPENED = (12,166,139)


def paint_mask(im,cam,xy,covered):
    """A single labelled ray pitch, supersampled at screen resolution."""
    pix = np.rint(cam.xy(np.column_stack([xy,np.zeros(len(xy))]))*2).astype(int)
    w,h = im.size
    mask = np.zeros((2*h,2*w),np.uint8)
    x,y = pix.T
    mask[y,x] = np.where(covered,1,2)
    from scipy.ndimage import maximum_filter
    mask = maximum_filter(mask,2)
    rgba = np.array([[0,0,0,0],[*COVER,181],[*OPENED,195]],np.uint8)[mask]
    border = binary_dilation(mask!=0,iterations=2)&~binary_erosion(mask!=0,iterations=2)
    rgba[border] = [249,253,254,245]
    overlay = Image.fromarray(rgba).resize(im.size,Image.Resampling.LANCZOS)
    im.paste(overlay,(0,0),overlay)


def compact(vertices,color):
    v,f = np.unique(np.ascontiguousarray(vertices,dtype='f'),axis=0,return_inverse=True)
    return v,mesh(v,f.reshape(-1,3),color,smooth=False)


class Rig:
    def __init__(self,s,j,gaps):
        self.t = forward(Kinematics(s.cfg),j,gaps)
        self.links = []
        for link,v,color in s.visual:
            if 'R_gripper_link' in link:
                color = [36,152,185]
            self.links.append((link,*compact(v,color)))

    def world(self,i):
        full,hand = [],[]
        for name,v,g in self.links:
            t = self.t[name][i]
            g[0][:,:3] = v@t[:3,:3].T+t[:3,3]
            full.append(g)
            if name.startswith(('R_','AR5-5_07R_link')):
                hand.append(g)
        return full,hand


def raster(view,obj,buf,shadow,mode):
    p,f = obj
    w,h,m = (view.sw,view.sw,view.sun) if mode else (view.w,view.h,view.cam)
    view.lib.raster(w,h,len(f),p.ctypes.data,f.ctypes.data,m.ctypes.data,view.sun.ctypes.data,
                    buf.ctypes.data,shadow.ctypes.data,mode)


def paint(view,objects,shadow,tracking=False):
    if tracking:
        data = view.cache
        data[:,:,0] = -100.
        view.image[:] = [226,235,240]
    else:
        data = view.cache.copy()
        if len(view.free):
            view.image.reshape(-1,3)[view.free] = view.base
    for g in objects:
        raster(view,g,data,shadow,0)
    view.lib.finish(view.w,view.h,view.sw,view.scale,data.ctypes.data,shadow.ctypes.data,
                    view.image.ctypes.data)
    return Image.fromarray(view.image).resize(view.size,Image.Resampling.LANCZOS)


class Shots:
    def __init__(self,out,d,aa=2):
        s = self.s = Room(out)
        self.rig = Rig(s,d['j'],d['gap'])
        self.tip = d['tip']
        self.main = View(s,(1080,838),'overview',override=MAIN,aa=aa)
        self.top = View(s,(748,410),'top',override=TOP,aa=aa)
        self.close = View(s,(748,410),'grasp',override=dict(DETAIL,center=[.45,-.28,.93]),aa=aa)
        self.floor = flat(box([0,0,-.07],[18,18,.14]),[222,230,234])

    def render(self,i,q,xy,mask):
        cloth = blanket(self.s,q)
        main,top,close = self.main,self.top,self.close
        full,hand = self.rig.world(i)
        shadow = main.shadow.copy()
        raster(main,cloth,main.cache,shadow,1)
        bird = paint(top,[cloth],shadow)
        paint_mask(bird,top,xy,mask)
        for obj in full:
            raster(main,obj,main.cache,shadow,1)
        scene = paint(main,[cloth]+full,shadow)
        T = self.tip[i]
        center = T[:3,3]-.032*T[:3,2]
        # Avoid looking down the slider axis in park. Ease the camera
        # towards the finger side while keeping world Z vertical.
        eye = np.array(DETAIL['eye'])
        dot = eye@T[:3,1]
        eye -= np.clip((abs(dot)-.75)*2.,0.,.60)*dot*T[:3,1]
        close.cam = ortho(eye,center,close.w,close.h,DETAIL['span'])
        detail = paint(close,[self.floor]+self.s.frame+self.s.person+[cloth]+hand,shadow,True)
        return scene,bird,detail
