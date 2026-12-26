"""Indexed RGB and raw Z streams. No simulator, renderer or torch imports."""
import ctypes as ct
import ctypes.util
from functools import lru_cache
from pathlib import Path
import hashlib,json,shutil,subprocess
import numpy as np
from common7 import sha,dump,read


def ffmpeg():
    exe = shutil.which('ffmpeg')
    if not exe:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    return exe


def rawreader(file,begin=None,frames=None):
    cmd = [ffmpeg(),'-nostdin','-loglevel','error','-xerror','-threads','1']
    if begin is not None:
        cmd += ['-ss',format(begin,'.10f')]
    cmd += ['-i',str(file),'-threads','1','-an']
    if frames is not None:
        cmd += ['-frames:v',str(frames)]
    return cmd+['-f','rawvideo','-pix_fmt','rgb24','pipe:1']


def read_rgb(file,fps,idx,shape):
    raw = subprocess.check_output(rawreader(file,idx/fps,1))
    return np.frombuffer(raw,np.uint8).reshape(*shape,3)


class RGBWriter:
    def __init__(self,path,shape,fps,r):
        h,w = shape
        self.path,self.shape,self.fps = path,shape,fps
        cmd = [ffmpeg(),'-nostdin','-loglevel','error','-n','-f','rawvideo',
               '-pix_fmt','rgb24','-video_size',f'{w}x{h}','-framerate',str(fps),'-i','pipe:0',
               '-an','-c:v',r['color_codec'],'-crf',str(r['crf']),'-g',str(r['keyframe_interval']),
               '-preset',r['preset'],'-threads','1','-filter_threads','1',
               '-vf','scale=out_color_matrix=bt709','-colorspace','bt709','-color_primaries','bt709',
               '-color_trc','bt709','-pix_fmt',r['pixel_format'],'-movflags','+faststart',str(path)]
        self.p = subprocess.Popen(cmd,stdin=subprocess.PIPE)
        self.n = 0
        self.hash = hashlib.sha256()

    def write(self,data):
        assert data.shape==(*self.shape,3) and data.dtype==np.uint8
        a = memoryview(np.ascontiguousarray(data)).cast('B')
        self.hash.update(a)
        self.p.stdin.write(a)
        self.n += 1

    def finish(self):
        self.p.stdin.close()
        assert self.p.wait()==0
        # Decode every frame. Require unbroken presentation times in encoded order.
        meta = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
              '-show_entries','stream=width,height,r_frame_rate,nb_frames:frame=best_effort_timestamp_time',
              '-of','json',str(self.path)]))
        s = meta['streams'][0]
        ts = [float(f['best_effort_timestamp_time']) for f in meta['frames']]
        assert self.shape==(s['height'],s['width']) and int(s['nb_frames'])==len(ts)==self.n
        np.testing.assert_allclose(ts,np.arange(self.n)/self.fps,atol=1.e-6,rtol=0)
        return dict(frames=self.n,decoded=len(ts),shape=list(self.shape),codec='H.264',
                    pre_encode_sha256=self.hash.hexdigest(),pts_max_s=float(np.max(abs(ts-np.arange(self.n)/self.fps))))


@lru_cache(None)
def zstd():
    name = ctypes.util.find_library('zstd')
    if not name:
        return None
    lib = ct.CDLL(name)
    s,p = ct.c_size_t,ct.c_void_p
    for fn,types in [('compressBound',[s]),('compress',[p,s,p,s,ct.c_int]),
                     ('decompress',[p,s,p,s]),('isError',[s])]:
        op = getattr(lib,'ZSTD_'+fn)
        op.argtypes,op.restype = types,ct.c_uint if fn=='isError' else s
    return lib


def zpack(data,level):
    lib = zstd()
    if lib is None:
        import zstandard
        return zstandard.ZstdCompressor(level=level).compress(data)
    bound = lib.ZSTD_compressBound(data.nbytes)
    buf = np.empty(bound,np.uint8)
    n = lib.ZSTD_compress(buf.ctypes.data,bound,data.ctypes.data,data.nbytes,level)
    assert not lib.ZSTD_isError(n)
    return memoryview(buf[:n])


def zunpack(data,n):
    lib = zstd()
    if lib is None:
        import zstandard
        return np.frombuffer(zstandard.ZstdDecompressor().decompress(data,max_output_size=n),np.uint8)
    out = np.empty(n,np.uint8)
    assert lib.ZSTD_decompress(out.ctypes.data,n,data,len(data))==n
    return out


def predict(a,last):
    # Difference in both image axes, reset on each first row & column.
    dx = np.empty_like(a)
    dx[:,0] = a[:,0]
    np.subtract(a[:,1:],a[:,:-1],out=dx[:,1:])
    dd = dx.copy()
    np.subtract(dx[1:],dx[:-1],out=dd[1:])
    if last is not None:
        dt = a-last
        if np.count_nonzero(dt)<np.count_nonzero(dd):
            return 1,dt
    return 0,dd


def restore(a,mode,prior):
    if mode==1:
        assert prior is not None
        return a+prior
    assert mode==0
    return a.cumsum(0,dtype='<u2').cumsum(1,dtype='<u2')


def depth_block(file,b,shape):
    with file.open('rb') as f:
        f.seek(b['offset'])
        raw = f.read(b['length'])
    assert len(raw)==b['length']
    n = len(b['mode'])
    size = int(np.prod(shape))*2*n
    planes = zunpack(raw,size).reshape(n,2,-1)
    val = planes.transpose(0,2,1).copy().view('<u2').reshape(n,*shape)
    d = ((val>>1)^(-(val&1))).astype('<u2')
    prior = None
    for i,mode in enumerate(b['mode']):
        prior = d[i] = restore(d[i],mode,prior)
    assert hashlib.sha256(d).hexdigest()==b['raw_sha256']
    return d


class DepthReader:
    def __init__(self,file):
        self.path = file
        self.index = read(file.with_suffix('.json'))
        self.start = -1

    def at(self,i):
        m = self.index
        if not 0<=i<m['frames']:
            raise IndexError(i)
        if self.start<0 or not self.start<=i<self.start+len(self.buf):
            b = m['blocks'][i//m['chunk']]
            self.start = b['first']
            self.buf = depth_block(self.path,b,m['shape'])
        return self.buf[i-self.start]


class DepthWriter:
    def __init__(self,path,shape,fps,r):
        self.path,self.shape = path,shape
        self.out = path.open('xb')
        self.chunk,self.level = r['depth_block'],r['depth_zstd_level']
        self.n,self.blocks = 0,[]
        self.h = hashlib.sha256()
        self.data = []

    def write(self,a):
        assert a.shape==self.shape and a.dtype==np.uint16
        a = np.ascontiguousarray(a,dtype='<u2')
        self.h.update(a)
        self.data.append(a.copy())
        self.n += 1
        if len(self.data)==self.chunk:
            self.flush()

    def flush(self):
        if not self.data:
            return
        h = hashlib.sha256()
        mode = []
        enc = np.empty((len(self.data),2,int(np.prod(self.shape))),np.uint8)
        for i,a in enumerate(self.data):
            h.update(a)
            how,x = predict(a,self.data[i-1] if i else None)
            mode.append(how)
            zz = (x<<1)^(-(x>>15))
            enc[i] = zz.reshape(-1,1).view(np.uint8).T
        data = zpack(enc,self.level)
        self.blocks.append(dict(first=self.n-len(mode),mode=mode,offset=self.out.tell(),
                                length=len(data),raw_sha256=h.hexdigest()))
        self.out.write(data)
        self.data.clear()

    def finish(self):
        self.flush()
        self.out.close()
        meta = dict(frames=self.n,shape=list(self.shape),codec='zstd-predict16',chunk=self.chunk,
                    raw_sha256=self.h.hexdigest(),blocks=self.blocks)
        dump(self.path.with_suffix('.json'),meta)
        out = hashlib.sha256()
        n = 0
        for block in self.blocks:
            frames = depth_block(self.path,block,self.shape)
            out.update(frames)
            n += len(frames)
        assert out.hexdigest()==meta['raw_sha256'] and self.n==n
        return dict(frames=n,decoded=n,shape=list(self.shape),codec=meta['codec'],raw_sha256=out.hexdigest())
