"""Re-render any saved control frame with RGB, optical depth and visible triangle ID."""
import argparse,ctypes as ct
from functools import lru_cache
import subprocess,tempfile
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from common7 import HERE,read,dump,sha,load,root
from replay import text,unit
from render import Room,blanket
from appearance7 import Rig


# Auxiliary view for inspecting the material at the foot of the bed.
OBLIQUE = dict(eye=[.82,.72,2.25],target=[.12,-.025,.82],fovy_deg=60)


@lru_cache(None)
def library():
    with tempfile.TemporaryDirectory() as d:
        so = Path(d)/'project7.so'
        subprocess.run(['g++','-O3','-std=c++17','-fopenmp','-fPIC','-shared',
                        str(HERE/'project7.cc'),'-o',str(so)],check=True)
        lib = ct.CDLL(str(so))
    lib.raster.argtypes = [ct.c_int]*3+[ct.c_void_p]*6+[ct.c_int]
    lib.lens.argtypes = [ct.c_int]*3+[ct.c_void_p]*3+[ct.c_float]+[ct.c_void_p]*3+[ct.c_int]
    lib.finish.argtypes = [ct.c_int]*3+[ct.c_float]+[ct.c_void_p]*3
    lib.raster.restype = lib.finish.restype = lib.lens.restype = None
    return lib


def calibration(camera,size):
    e = np.array(camera['eye'])
    z = unit(np.array(camera['target'])-e)
    x = unit(np.cross(z,[0.,0.,1.]))
    y = np.cross(z,x)
    a = np.stack([x,y,z])
    w,h = size
    focal = h/(2*np.tan(np.deg2rad(camera['fovy_deg'])*.5))
    K = np.array([[focal,0,(w-1)/2],[0,focal,(h-1)/2],[0,0,1]])
    E = np.c_[a,-a@e]
    return K,E


class Project:
    def __init__(self,src,size,camera='proposed'):
        self.room = s = Room(src)
        # Material UV is not a world XY coordinate after yaw.
        s.uv = np.indices((61,31)).reshape(2,-1).T*.03
        self.w,self.h = size
        with np.load(src/'frames.npz',allow_pickle=False) as f:
            self.d = d = {k:f[k] for k in ('tick','j','gap','q','phase')}
        self.rig = Rig(s,d['j'],d['gap'])
        self.cam = s.cfg['cameras'][camera] if isinstance(camera,str) else camera
        self.K,self.E = calibration(self.cam,size)
        self.extr = np.ascontiguousarray(self.E,dtype='f')
        self.lib = library()
        self.pixels = np.zeros((self.h,self.w,7),'f')
        self.pixels[:,:,0] = -100
        self.face = np.full((self.h,self.w),-1,'i')
        self.shadow = np.full((2048,2048),-100,'f')
        for obj in s.frame+s.person:
            self.draw(obj,self.pixels,self.shadow,self.face,False)

    def draw(self,obj,data,shadow,face,shell):
        points,faces = obj
        args = (len(faces),points.ctypes.data,faces.ctypes.data)
        sun = self.room.sun.ctypes.data
        self.lib.raster(2048,2048,*args,sun,sun,data.ctypes.data,shadow.ctypes.data,1)
        self.lib.lens(self.w,self.h,*args,self.extr.ctypes.data,self.K[0,0],sun,data.ctypes.data,
                      face.ctypes.data,int(shell))

    def frame(self,i):
        data,shadow,face = self.pixels.copy(),self.shadow.copy(),self.face.copy()
        rgb = np.full((self.h,self.w,3),[226,234,238],np.uint8)
        for obj in self.rig.world(i)[0]:
            self.draw(obj,data,shadow,face,False)
        self.draw(blanket(self.room,self.d['q'][i]),data,shadow,face,True)
        self.lib.finish(self.w,self.h,2048,self.K[0,0]/1.45,data.ctypes.data,
                        shadow.ctypes.data,rgb.ctypes.data)
        z = -data[:,:,0]
        z[z==100] = np.nan
        return rgb,z,face


def alignment(q,f,face,z,K,E):
    # Independent float64 ray/triangle check for every visible cloth pixel.
    y,x = np.nonzero(face>=0)
    if not len(x):
        return {'pixels':0}
    ray = np.c_[x,y,np.ones(len(y))]@np.linalg.inv(K).T
    v = q[f[face[y,x]]].astype(float)@E[:,:3].T+E[:,3]
    a,b,c = v.transpose(1,0,2)
    dot = lambda u,v:np.einsum('ij,ij->i',u,v)
    n = np.cross(b-a,c-a)
    depth = dot(a,n)/dot(ray,n)
    diff = np.abs(depth-z[y,x])
    v2 = v@K.T
    uv = v2[:,:,:2]/v2[:,:,2:]
    a,b,c = uv.transpose(1,0,2)
    pixel = np.c_[x,y]
    u,w = b-a,c-a
    det = lambda m,n:m[:,0]*n[:,1]-m[:,1]*n[:,0]
    den = det(u,w)
    s,t = det(pixel-a,w)/den,det(u,pixel-a)/den
    edge = (a*np.maximum(0,1-s-t)[:,None]+b*np.maximum(0,s)[:,None]+
            c*np.maximum(0,t)[:,None])/np.maximum(1,np.maximum(0,1-s-t)+np.maximum(0,s)+np.maximum(0,t))[:,None]
    px = np.linalg.norm(pixel-edge,axis=1)
    assert np.isfinite(diff).all() and np.quantile(diff,.99)<1.e-4 and px.max()<.03
    return dict(pixels=len(x),triangles=len(np.unique(face[y,x])),
                median_abs_mm=float(np.median(diff)*1.e3),p99_abs_mm=float(np.quantile(diff,.99)*1.e3),
                max_abs_mm=float(diff.max()*1.e3),max_outside_px=float(px.max()))


def render(src,dest,ids,size=(392,392),camera='proposed'):
    dest.mkdir(parents=True,exist_ok=True)
    m = read(src/'record.json')
    assert sha(src/'frames.npz')==m['frames_sha256']
    p = Project(src,size,camera)
    d = p.d
    if not ids:
        ids = list(range(len(d['tick'])))
    timing = np.loadtxt(src/'time.csv',delimiter=',',skiprows=1,ndmin=2)
    rows = []
    for i in ids:
        assert 0<=i<len(d['tick'])
        tick = int(d['tick'][i])
        np.testing.assert_allclose(timing[i],[i,tick,tick/120],atol=1.e-9,rtol=0.)
        rgb,depth,face = p.frame(i)
        q,f = d['q'][i],p.room.faces
        result = alignment(q,f,face,depth,p.K,p.E)
        image = dest/f'{tick:05d}.png'
        data = image.with_suffix('.npz')
        Image.fromarray(rgb).save(image)
        np.savez_compressed(data,depth=depth,face=face,tick=tick,frame=i,q=q,
                            j=d['j'][i],gap=d['gap'][i])
        rows.append(dict(frame=i,tick=tick,time_s=tick/120,phase=d['phase'][i],
                         rgb=sha(image),data=sha(data),**result))
        print(i,tick,rows[-1]['phase'],result,flush=True)
    np.savez_compressed(dest/'geometry.npz',K=p.K,E=p.E,faces=f)
    dump(dest/'projection.json',dict(source=str(src),frames=m['frames_sha256'],camera=p.cam,
         width_height=list(size),K=p.K,world_to_camera=p.E,rows=rows,
         format='RGB8; metres along forward +Z, +X right, +Y down; pixel (0,0) at first centre. '
                'face is the visible material triangle, -1 on background or obstructed by the robot.'))


def sample(src,dest,camera='proposed'):
    events = read(src/'events.json')
    choose = [e['tick'] for e in events if e['event'] in ('state','close','release') or
              (e['event']=='stage' and e['phase'] in ('to_knee','spread'))]
    assert len(choose)==9 and len(set(choose))==9
    render(src,dest,[(t-1440)//5 for t in choose],camera=camera)
    img = Image.new('RGB',(1200,1350),'#13232e')
    d = ImageDraw.Draw(img)
    m = read(dest/'projection.json')
    assert all(r['pixels'] for r in m['rows'])
    for i,r in enumerate(m['rows']):
        tick = r['tick']
        x,y = (i%3)*400+4,(i//3)*450+5
        pic = Image.open(dest/f'{tick:05d}.png')
        img.paste(pic,(x,y))
        label = f"{tick}   /   {r['phase']}"
        text(d,x+7,y+417,label,19,'#ebf4f9',True)
        text(d,x+383,y+418,f"{r['pixels']:,} px",17,'#84cfc6',False,'rm')
    img.save(dest/'frames.jpg',quality=93)


if __name__=='__main__':
    a = argparse.ArgumentParser()
    a.add_argument('src',type=Path)
    a.add_argument('dest',type=Path)
    a.add_argument('--sample',action='store_true')
    a.add_argument('--frames',nargs='*',type=int)
    a.add_argument('--size',nargs=2,type=int,default=(392,392))
    a.add_argument('--oblique',action='store_true')
    opt = a.parse_args()
    cam = OBLIQUE if opt.oblique else 'proposed'
    if opt.sample:
        sample(opt.src,opt.dest,cam)
    else:
        render(opt.src,opt.dest,opt.frames,opt.size,cam)
