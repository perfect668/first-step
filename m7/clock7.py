"""Lossless full 120 Hz cloth positions. Stored once, including failed tails."""
from pathlib import Path
import subprocess
import numpy as np
from common7 import digest,sha,dump,read


def unpack(p):
    buf = subprocess.run(['zstd','-d','-q','-c',str(p)],check=True,stdout=subprocess.PIPE).stdout
    dx = np.frombuffer(buf,np.uint8).reshape(4,-1).T.copy().view('<u4').reshape(-1,1891,3)
    return np.cumsum(dx,axis=0,dtype='<u4').view('<f4')


def store_positions(folder,q,mode='recorded'):
    assert q.dtype==np.float32 and q.shape[1:]==(1891,3) and np.isfinite(q).all()
    path = folder/'q120.zst'
    if not path.exists():
        bits = np.ascontiguousarray(q).view('<u4')
        diff = np.empty_like(bits)
        diff[0] = bits[0]
        np.subtract(bits[1:],bits[:-1],out=diff[1:])
        data = diff.reshape(-1,1).view(np.uint8).T.copy()
        subprocess.run(['zstd','-4','-q','-o',str(path)],input=data.tobytes(),check=True)
    np.testing.assert_array_equal(unpack(path),q)
    dump(folder/'q120.json',dict(first_tick=1440,last_tick=len(q)+1439,source=mode,codec='zstd-planar-u32-diff',
        shape=q.shape,raw_sha256=digest(q),file_sha256=sha(path)))
