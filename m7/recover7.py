"""Restore only missing 120 Hz samples from the pre-RGB-D archive.
This never executes a policy, selects a grip, or supplies training labels.
Accept a recovery only if the complete original raw SHA-256 is reproduced.
"""
import os,sys,hashlib,tempfile,subprocess
import numpy as np
from pathlib import Path
from common7 import root,read,dump,load,sha,teacher,digest,HERE
from clock7 import store_positions,unpack


def replay(p):
    import simulation
    from scene7 import placement
    from cloth import Grip,flags
    meta = read(p/'record.json')
    m = load(p/'motion.npz')
    control = load(p/'frames.npz')
    events = read(p/'events.json')
    c = read(p/'config.json')
    with placement(c):
        e = simulation.initialize(c)
    for _ in range(1440):
        e.advance()
    w = e.world
    free = flags(w).numpy().copy()
    before = w.target.numpy().copy()
    q,v = [np.empty((len(m['tick']),1891,3),np.float32) for _ in range(2)]
    q[0],v[0] = e.observe()
    np.testing.assert_array_equal(q[0],control['q'][0])
    close = {a['tick']:a for a in events if a['event']=='close'}
    release = {a['tick']+1:a for a in events if a['event']=='release'}
    grip = None
    for i,t in enumerate(m['tick'][1:],1):
        if t in release:
            assert grip is not None and release[t]['ids']==grip.ids.tolist()
            mask = flags(w).numpy().copy()
            mask[grip.ids] = free[grip.ids]
            for node in grip.ids:
                w.target[int(node)].copy_(before[node])
            flags(w).copy_(mask)
            grip = None
        if grip is not None:
            grip.T,grip.width = m['tip'][i],m['gap'][i]
            grip.drive(w)
        e.advance()
        q[i],v[i] = e.observe()
        if t in close and close[t]['ids']:
            a = close[t]
            grip = Grip(m['tip'][i],m['gap'][i],np.array(a['ids'],np.int32),np.array(a['local_m']))
            grip.bind(w,free)
        if i%5==0:
            assert np.array_equal(q[i],control['q'][i//5]),(i,'q')
            assert np.array_equal(v[i],control['v'][i//5]),(i,'v')
    with tempfile.TemporaryFile() as f:
        np.savez(f,**m,q=q,v=v)
        f.seek(0)
        result = hashlib.file_digest(f,'sha256').hexdigest()
    assert meta['source']==result,(meta['source'],result)
    store_positions(p,q,'verified_motion_replay')
    return result


def recover(o):
    ds = read(o/'dataset.json')
    old = os.environ.get('R6')
    log = []
    for key in ds['train']+ds['validation']:
        p = teacher(key)
        rec = read(p/'record.json')
        if not (p/'raw.npz').exists() and not (p/'q120.zst').exists():
            if rec['last']==1440:
                with np.load(p/'frames.npz') as f:
                    store_positions(p,f['q'],'single_frame')
            elif old and key in ('tr01','tr02') and (
                 z:=Path(old)/('minus10' if key=='tr01' else 'minus20')/'A/raw.npz').is_file() and sha(z)==rec['source']:
                with np.load(z) as f:
                    store_positions(p,f['q'],'M6_A_same_sha256')
            else:
                subprocess.run([sys.executable,'-Bu',str(HERE/'recover7.py'),key],check=True)
        if (p/'raw.npz').is_file():
            assert sha(p/'raw.npz')==rec['source']
            how = 'raw'
        else:
            how = read(p/'q120.json')['source']
            q = unpack(p/'q120.zst')
            assert len(q)==rec['last']-1439
            with np.load(p/'frames.npz') as f:
                np.testing.assert_array_equal(q[::5],f['q'])
        log.append(dict(key=key,source=how,original=rec['source'],ticks=rec['last']-1439))
        print('120HZ',key,how,flush=True)
    dump(o/'retention.json',log)


if __name__=='__main__':
    if len(sys.argv)==2:
        print('SAME_RAW',sys.argv[1],replay(teacher(sys.argv[1])),flush=True)
    else:
        recover(root())
