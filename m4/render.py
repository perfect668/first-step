"""Rasterize recorded blanket vertices on the fixed H1 and XYY CAD assembly."""
from pathlib import Path
import ctypes as ct
import json,subprocess,tempfile
from functools import lru_cache
import numpy as np
from scipy.spatial import ConvexHull
from PIL import Image
from replay import box,unit
from geometry import load_scene
from assets import robot,visuals,bed_meshes
from wardrobe import mesh,manikin
from assess import save


@lru_cache(None)
def library():
    with tempfile.TemporaryDirectory() as d:
        so=Path(d)/"draw.so"
        subprocess.run(["g++","-O3","-fopenmp","-std=c++17","-ffast-math","-fPIC","-shared",
            str(Path(__file__).with_name('draw.cc')),"-o",str(so)],check=True)
        lib=ct.CDLL(str(so))
    lib.raster.argtypes=[ct.c_int]*3+[ct.c_void_p]*6+[ct.c_int]
    lib.finish.argtypes=[ct.c_int]*3+[ct.c_float]+[ct.c_void_p]*3
    lib.raster.restype=lib.finish.restype=None
    return lib


def flat(tris,col):
    return mesh(tris,np.arange(tris.size//3).reshape(-1,3),col,smooth=False)


def blanket(s,q):
    return mesh(q,s.faces,[250,177,48],2,s.uv)


def ortho(eye,center,w,h,span):
    z=unit(eye)
    x=unit(np.cross([0,0,1],z)) if np.linalg.norm(z[:2])>1.e-6 else np.array([1.,0.,0.])
    down=np.cross(x,z)
    rot=np.stack((x,down,z))
    m=rot.copy()
    m[:2]*=w/span
    return np.ascontiguousarray(np.c_[m,[w*.5,h*.5,0]-m@center],dtype='f')


class Room:
    def __init__(self,out):
        self.cfg=c=json.loads((out/"config.json").read_text())
        self.out=out
        self.bed,self.body,self.info=load_scene(c)
        raw=np.load(out/'mesh.npz')
        self.faces=raw["faces"]
        self.near=raw["near"]
        self.uv=raw['rest'][:,:2]-raw['rest'][0,:2]
        self.frame=[]
        for k,tag,col,v,f in bed_meshes(c,self.info):
            if tag=='grip':
                col=[85,166,101]
            self.frame.append(mesh(v,f,col))
        for k,color in [('pad',[181,207,219]),('pillow',[243,240,228])]:
            v=self.bed[k]
            self.frame.append(flat(box(v.mean(0),np.ptp(v,axis=0)),color))
        # Metal extension of the original vertical lift.
        self.frame.append(flat(box([0,0,.519],[.12,.087,.19]),[153,168,175]))
        self.person=list(manikin(c,self.info))
        self.model=robot(c)
        self.visual=list(visuals(self.model))
        self.parked=self.arm(c["h1"]["park"])
        self.sun=ortho([-.42,.28,1],[0,0,.8],2048,2048,3.9)

    def arm(self,q):
        poses=self.model.poses(q,self.cfg['h1']['opening'])
        return [flat(v@poses[k][:3,:3].T+poses[k][:3,3],c) for k,v,c in self.visual]


class View:
    def __init__(self,room,size,name,person=True,arm=False,aa=2,override=None):
        self.s=room
        self.size=size
        self.aa=aa
        self.w,self.h=w,h=[i*aa for i in size]
        self.sw=2048
        self.lib=library()
        self.a=override or room.cfg["cameras"][name]
        self.scale=w/self.a["span"]
        self.cam=ortho(np.array(self.a["eye"]),self.a["center"],w,h,self.a["span"])
        self.sun=room.sun
        self.cache=np.zeros((h,w,7),dtype='f')
        self.cache[:,:,0]=-100.
        self.shadow=np.full((self.sw,self.sw),-100.,dtype='f')
        self.image=np.empty((h,w,3),dtype=np.uint8)
        self.image[:]=np.linspace([235,241,244],[218,230,235],h)[:,None,:]
        if name in ("overview","gown","grasp"):
            self.draw(flat(box([0,0,-.07],[18,18,.14]),[222,230,234]),self.cache,self.shadow)
        for g in room.frame+(room.person if person else []):
            self.draw(g,self.cache,self.shadow)
        if arm is not False:
            for g in (room.parked if arm is True else room.arm(arm)):
                self.draw(g,self.cache,self.shadow)
        self.free=np.flatnonzero(self.cache[:,:,0].ravel()<-99)
        self.base=self.image.reshape(-1,3)[self.free]

    def draw(self,obj,buf,shadow):
        p,f=obj
        for mode,w,h,m in ((1,self.sw,self.sw,self.sun),(0,self.w,self.h,self.cam)):
            self.lib.raster(w,h,len(f),p.ctypes.data,f.ctypes.data,m.ctypes.data,self.sun.ctypes.data,
                            buf.ctypes.data,shadow.ctypes.data,mode)

    def xy(self,p):
        return (np.asarray(p)@self.cam[:2,:3].T+self.cam[:2,3])/self.aa

    def info(self):
        m=self.cam.astype(float)
        m[:2]/=self.aa
        return dict(projection='orthographic',width_height_px=self.size,
              world_xyz1_to_uv_depth=m,axis_towards_camera=m[2,:3],target=self.a["center"],span_m=self.a["span"])

    def render(self,q=None):
        data=self.cache
        shadow=self.shadow
        if q is not None:
            data,shadow=data.copy(),shadow.copy()
            self.draw(blanket(self.s,q),data,shadow)
        if len(self.free)>0:
            self.image.reshape(-1,3)[self.free]=self.base
        self.lib.finish(self.w,self.h,self.sw,self.scale,data.ctypes.data,shadow.ctypes.data,self.image.ctypes.data)
        return Image.fromarray(self.image).resize(self.size,Image.Resampling.LANCZOS)


if __name__=="__main__":
    import sys,time
    out=Path(sys.argv[1])
    room=Room(out)
    final=np.load(out/"S0.npz")["q"]
    for key,size in [("gown",(1500,720)),("overview",(1100,900)),("top",(770,401)),("side",(770,401))]:
        view=View(room,size,key,arm=key=="overview")
        start=time.perf_counter()
        view.render(None if key=='gown' else final).save(out/(key+".png"))
        print(key,round(time.perf_counter()-start,3),flush=True)
        del view
