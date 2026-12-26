"""Perspective RGB-D optics and kinematic mounts. No policy or simulator steps."""
from pathlib import Path
import ctypes as ct
from copy import deepcopy
import numpy as np
from common7 import read,sha,dump,HERE,digest
from camera7 import library
from geometry7 import pose,intrinsics,rays,pixels,distortion
from render import Room,mesh,ortho
from appearance7 import Rig
from audit import forward
from motion import Kinematics

CONFIG = HERE/'config/cameras.json'
CHANNELS = ('rgb','depth')


def merge(dst,patch):
    for k,v in patch.items():
        if isinstance(v,dict) and isinstance(dst.get(k),dict):
            merge(dst[k],v)
        else:
            dst[k] = deepcopy(v)
    return dst


def settings(path=CONFIG,updates=()):
    cfg = read(path)
    for patch in updates:
        change = read(patch)
        assert change['version']!=cfg['version']
        merge(cfg,change)
    assert cfg['clock_hz']==120 and cfg['control_hz']==24
    assert any(d['enabled'] for d in cfg['devices'].values())
    for name,d in cfg['devices'].items():
        assert name in ('kinect_top','orbbec_head')
        for k in ('mount','stereo',*CHANNELS):
            assert d[k]['status'] in ('provisional','calibrated') and d[k]['source']
        for k in CHANNELS:
            op = d[k]
            assert op['width']>0 and op['height']>0 and op['fps']>0 and op['latency_s']>=0
            assert op['fx']>0 and op['fy']>0 and np.isfinite(intrinsics(op)).all()
            dist = op['distortion']
            assert len(dist['coefficients'])==dict(none=0,brown_conrady=5,rational=8)[dist['model']]
        dep = d['depth']
        assert 0<dep['range_m'][0]<dep['range_m'][1]<dep['unit_m']*65535
        assert 0<=dep['invalid']<=65535
        assert not dep['range_m'][0]<=dep['invalid']*dep['unit_m']<=dep['range_m'][1]
        assert 0<=dep['dropout_probability']<=1 and dep['noise_sigma_mm']>=0
        pose(d['mount']['T_parent_rgb'])
        pose(d['stereo']['T_rgb_depth'])
        if name=='kinect_top':
            assert d['mount']['parent']=='bed'
    return cfg


def remap(op):
    w,h = op['width'],op['height']
    if not any(op['distortion']['coefficients']):
        return None,(w,h,0,0)
    v,u = np.indices((h,w))
    x,y = rays(u,v,op)
    xi = np.rint(x*op['fx']+op['cx']).astype(int)
    yi = np.rint(y*op['fy']+op['cy']).astype(int)
    l,t = min(0,xi.min()),min(0,yi.min())
    return (yi-t,xi-l),(int(max(xi.max()+1,w)-l),int(max(yi.max()+1,h)-t),int(-l),int(-t))


def cameras(cfg,scene,j,gap):
    # Legacy trajectories have the same fixed neck/head values in every call
    # to FK. Only recorded joints may move in this rendering pass.
    kin = Kinematics(scene)
    fixed = cfg['head_joints']
    for k in ('Head_joint','Neck_joint'):
        assert kin.r.home[k]==fixed[k],(k,kin.r.home[k],fixed[k])
    links = forward(kin,j,gap)
    ident = np.tile(np.eye(4),(len(j),1,1))
    data = dict(T_bed_base=links['base_link'],T_bed_Head_link=links['Head_link'],
                T_base_Head_link=np.linalg.inv(links['base_link'])@links['Head_link'],
                Neck_joint=np.full(len(j),fixed['Neck_joint']),Head_joint=np.full(len(j),fixed['Head_joint']))
    for name,d in cfg['devices'].items():
        if not d['enabled']:
            continue
        parent = d['mount']['parent']
        mount = ident if parent=='bed' else links[parent]
        joint = np.linalg.inv(data['T_bed_base'])@mount
        chain = mount if parent=='bed' else data['T_bed_base']@joint
        rgb = chain@pose(d['mount']['T_parent_rgb'])
        data[name+'_T_bed_mount'] = mount
        for channel in CHANNELS:
            label = name+'_'+channel
            T = rgb if channel=='rgb' else rgb@pose(d['stereo']['T_rgb_depth'])
            data[label+'_K'] = intrinsics(d[channel])
            data[label+'_T_bed_optical'] = T
            data[label+'_T_optical_bed'] = np.linalg.inv(T)
            np.testing.assert_allclose(T@data[label+'_T_optical_bed'],ident,atol=1.e-10)
    return data


def rasterizer():
    lib = library()
    ptr,i,f = ct.c_void_p,ct.c_int,ct.c_float
    lib.sensor.argtypes = [i]*3+[ptr]*7+[i]*2
    lib.shade7.argtypes = [i,i,ptr,ptr,ptr]
    lib.zpixels.argtypes = [i,f,f,f,i,ptr,ptr]
    lib.sensor.restype = lib.shade7.restype = lib.zpixels.restype = None
    return lib


class Lens:
    def __init__(self,dev,channel,config,parent,cal):
        self.depth = channel=='depth'
        self.key = dev+'_'+channel
        self.op = op = config[channel]
        self.scene = parent
        self.cache = None
        self.extr = np.ascontiguousarray(cal[self.key+'_T_optical_bed'][:,:3],dtype='f')
        self.remap,(w,h,l,t) = remap(op)
        self.w,self.h = w,h
        self.record = dict(internal_shape=[w,h],origin_offset=[l,t],resample=(
                    'none' if self.remap is None else 'inverse Brown mapping, nearest Z and RGB'),
                    internal_K=(np.array([[1,0,l],[0,1,t],[0,0,1]])@intrinsics(op)).tolist())
        self.cam = np.array([op['fx'],op['fy'],op['cx']+l,op['cy']+t,parent.render['near_clip_m']],dtype='f')
        self.pix = np.empty((h,w,7),'f')
        self.face = np.empty((h,w),'i')
        self.dst = np.empty((h,w),np.uint16) if self.depth else np.empty((h,w,3),np.uint8)
        if config['mount']['parent']=='bed':
            self.start()
            for obj in parent.static:
                self.draw(0,obj,-2)
            self.cache = self.pix.copy(),self.face.copy()

    def start(self):
        if self.cache is None:
            self.pix[:,:,0] = -100.
            self.face.fill(-1)
        else:
            self.pix[:] = self.cache[0]
            self.face[:] = self.cache[1]

    def draw(self,i,geom,kind):
        a,b = geom
        r = self.scene
        r.lib.sensor(self.w,self.h,len(b),a.ctypes.data,b.ctypes.data,
               self.extr[i].ctypes.data,self.cam.ctypes.data,r.sun.ctypes.data,
               self.pix.ctypes.data,self.face.ctypes.data,kind,self.depth)

    def output(self,seed):
        s = self.scene
        op = self.op
        if self.depth:
            s.lib.zpixels(self.w*self.h,*op['range_m'],op['unit_m'],op['invalid'],
                          self.pix.ctypes.data,self.dst.ctypes.data)
        else:
            self.dst[:] = s.render['background_rgb']
            s.lib.shade7(self.w*self.h,s.sw,self.pix.ctypes.data,s.shadow.ctypes.data,self.dst.ctypes.data)
        a,face = self.dst,self.face
        if self.remap is not None:
            a,face = a[self.remap],face[self.remap]
        if self.depth and (op['noise_sigma_mm'] or op['dropout_probability']):
            rng = np.random.default_rng(seed)
            ok = a!=op['invalid']
            val = a.astype(float)*op['unit_m']+rng.normal(0,op['noise_sigma_mm']*.001,a.shape)
            ok &= (val>=op['range_m'][0])&(val<=op['range_m'][1])&(rng.random(a.shape)>=op['dropout_probability'])
            a = np.where(ok,np.rint(val/op['unit_m']),op['invalid']).astype(np.uint16)
        if not self.depth and s.render['color_noise_sd']:
            rng = np.random.default_rng(seed)
            a = np.clip(a+rng.normal(0,s.render['color_noise_sd'],a.shape),0,255).astype('u1')
        return a,face


class Render:
    def __init__(self,src,config,m):
        self.config = config
        self.render = r = config['render']
        self.lib = rasterizer()
        self.room = room = Room(src)
        # Material UV belongs to the unrotated original blanket pattern.
        room.uv = np.indices((61,31)).reshape(2,-1).T*.03
        self.static = room.frame+room.person
        self.rig = Rig(room,m['j'],m['gap'],r['h1_finish'])
        self.links = [name for name,_,_ in self.rig.links]
        self.cal = cal = cameras(config,room.cfg,m['j'],m['gap'])
        self.sw = sw = r['shadow_px']
        self.sun = ortho(r['light'],[0,0,.8],sw,sw,3.9)
        self.shadow = np.full((sw,sw),-100.,'f')
        for obj in self.static:
            self.cast(obj)
        self.initial = self.shadow.copy()
        self.eyes = {}
        for name,device in config['devices'].items():
            if not device['enabled']:
                continue
            for channel in CHANNELS:
                lens = Lens(name,channel,device,self,cal)
                self.eyes[lens.key] = lens

    def cast(self,obj):
        a,b = obj
        self.lib.raster(self.sw,self.sw,len(b),a.ctypes.data,b.ctypes.data,
            self.sun.ctypes.data,self.sun.ctypes.data,self.shadow.ctypes.data,self.shadow.ctypes.data,1)

    def frame(self,i,tick,q,wanted=None):
        active = [v for n,v in self.eyes.items() if wanted is None or n in wanted]
        robot = self.rig.world(i)[0]
        cloth = mesh(q,self.room.faces,self.render['cloth_diffuse'],2,self.room.uv)
        if any(not v.depth for v in active):
            self.shadow[:] = self.initial
            for obj in [cloth,*robot]:
                self.cast(obj)
        data = {}
        for lens in active:
            lens.start()
            lens.draw(i,cloth,1)
            if lens.cache is None:
                for obj in self.static:
                    lens.draw(i,obj,-2)
            for idx,obj in enumerate(robot):
                lens.draw(i,obj,-10-idx)
            seed = [self.config['seed'],int(tick),sum(map(ord,lens.key))]
            data[lens.key] = lens.output(seed)
        return data
