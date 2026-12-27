"""Old-frame diagnostics only. Never creates a formal episode.

Run raw first. Characterize edges, M5 support intersection, estimated jaw residual
and EnJade drift at 1 physics tick, 1 and 5 controller steps. No commanded motion.
"""
import ctypes as ct
import os, argparse, time
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from common9 import Z,R,O,E,load,read,dump,nominal,digest,table,rows,sha
from cloth import Grip
from worlds import now, Snapshot, Pool
from geometry import load_scene
from pinch import capture
from motion import CLOSED

OLD=Z/'dev/probes'
SAMPLES={'fold':('formal/ab05/A','S1'),'held':('formal/ab02/B',2130),
         'pull':('formal/ab02/B',2460),'spread':('formal/ab02/B',4305)}

def diag(q,mesh,cfg):
    bed,body,_=load_scene(cfg)
    fn=ct.CDLL(os.environ['M5_LIB']+'/depth.so').depth
    fn.argtypes=[ct.c_int]*4+[ct.c_void_p]*5
    fn.restype=None
    q=np.ascontiguousarray(q,'f')
    f=np.ascontiguousarray(mesh['faces'],'i4')
    gap=1.e5
    worst=None
    hits=0
    for name,p in {**bed,**body}.items():
        eq=np.ascontiguousarray(ConvexHull(p).equations,'d')
        bounds=np.ascontiguousarray([p.min(0),p.max(0)],'d')
        a=np.empty((1,4),'d')
        fn(1,q.shape[0],len(f),len(eq),*[v.ctypes.data for v in (q,f,eq,bounds,a)])
        hits+=int(a[0,2])
        if a[0,0]<gap:
            gap=a[0,0]
            worst=name
    e=np.unique(np.sort(np.r_[f[:,[0,1]],f[:,[1,2]],f[:,[0,2]]],1),axis=0)
    lengths=lambda q:np.linalg.norm(q[e[:,0]]-q[e[:,1]],axis=-1)
    l=lengths(q)*1e3
    rat=l/(lengths(mesh['rest'])*1e3)
    return dict(min_mm=l.min(),min_ids=e[l.argmin()],max_mm=l.max(),below_half=(rat<.5).sum(),
                peak_ratio=rat.max(),min_ratio=rat.min(),min_gap_mm=gap,part=worst,
                penetrating_tri_part_pairs=hits,edge1866_1867_mm=np.linalg.norm(q[1866]-q[1867])*1e3)

def fixture(name):
    ep,t=SAMPLES[name]
    idx=int(next(r['idx'] for r in rows(E/'evidence/episodes.csv') if r['episode']==ep))
    src=O/ep
    frame=load(src/'frames.npz')
    pred=np.load(R/'comparison/prediction.npy',mmap_mode='r')
    a=load(E/'evidence/comparison/coverage.npz')
    def at(t):
        j,=np.where((a['episode']==idx)&(a['tick']==t))[0]
        return np.array(pred[j])
    c,mesh=nominal()
    if t=='S1':
        f=E/'evidence/comparison/checkpoints.npz'
        m=load(f)
        j,=np.flatnonzero((m['episode']==idx)&(m['state']=='S1'))
        t=int(m['tick'][j])
        gt,q=[m[k+'_mesh'][j] for k in ('truth','rgb')]
        mm=lambda g:np.linalg.norm(g[1866]-g[1867])*1000
        assert abs(mm(gt)-29.84)<.02 and abs(mm(q)-.78)<.02,(mm(gt),mm(q))
        np.testing.assert_array_equal(at(t),q)
    else:
        q=at(t)
    i,=np.flatnonzero(frame['tick']==t)
    truth=frame['q'][i]
    if name=='fold':np.testing.assert_array_equal(truth,gt)
    tip=frame['tip'][i]
    arm=frame['j'][i]
    gap=frame['gap'][i]
    g=Grip.empty(tip,gap)
    note=dict(episode=ep,tick=t,frame=int(i),estimated=None)
    if gap==CLOSED:
        assert frame['count'][i]>0
        k=np.flatnonzero((frame['gap'][:i]>.00400001))[-1]+1
        q0=at(int(frame['tick'][k]))
        g0=Grip.empty(frame['tip'][k],frame['gap'][k])
        what=capture(g0,q0,mesh)
        note.update(estimated=g0.state(),capture=what,closure=int(frame['tick'][k]))
        # A positive *diagnostic* fixture even if RGB would have refused to lift:
        # take the boundary segment nearest the closing pose on the RGB estimate
        # and centre it in an ideal 30 mm jaw-aligned rest pose (no true IDs).
        if not len(g0.ids):
            a=mesh['foot' if name=='spread' else 'near']
            p=(q0[a[1:]]+q0[a[:-1]])/2
            i0=np.argmin(np.linalg.norm(p-g0.T[:3,3],axis=1))
            g0.ids=a[i0:i0+2].astype(np.int32)
            g0.local=np.array([[.015,0.,-.00023],[-.015,0.,-.00023]])
            note['artificial_positive_for_probe']=True
        g.ids=g0.ids
        g.local=g0.local
    return c,mesh,truth,q,Snapshot(q,g,arm,t,'probe'),note

def test(name,mode):
    path=OLD/(name+'-'+mode)
    path.mkdir(exist_ok=True,parents=True)
    c,mesh,truth,q,obs,note=fixture(name)
    if mode=='truth':
        # Only this labelled control uses the recorded TRUE material constraints.
        q=truth
        if len(obs.grip.ids):
            src=O/note['episode']
            ev=next(r for r in read(src/'events.json') if r['event']=='close' and r['tick']==note['closure'])
            obs.grip.ids=np.array(ev['ids'],'i4')
            obs.grip.local=np.array(ev['local_m'])
    elif mode!='raw':
        from condition9 import condition
        q,report=condition(q,obs.grip,mesh)
        note['conditioning']=report
    g=obs.grip
    obs.q=q
    residual=lambda p:float(np.max(np.linalg.norm(p[g.ids]-g.target(),axis=1),initial=0.)*1.e3)
    info=dict(name=name,mode=mode,**note,input=diag(q,mesh,c),ground=diag(truth,mesh,c),grip=g.state(),
              pin_mismatch_mm=residual(q),input_sha=digest(q),errors=[],samples=[])
    dump(path/'before.json',info)
    print(name,mode,'initial',info['input'],'pin',info['pin_mismatch_mm'],flush=True)
    pool=Pool(c,1)
    # Warm up with the *same* input. Do not hide a failed warm-up.
    frames={'start':q,'truth':truth}
    for kind,counts in [('cold',[1]),('measured',[1,5,25])]:
        t0=now()
        pool.start(obs,audit=mode!='raw')
        reset=now()-t0
        t0=now()
        done=0
        for n in counts:
            for _ in range(n-done):
                pool.drive(0,g.T,g.width)
                pool.run.launch(1)
            status=pool.run.result()
            p=pool.read()[0]
            elapsed=1000*(now()-t0)
            done=n
            finite=bool(np.isfinite(p).all())
            r=dict(run=kind,ticks=n,control=n/5,reset_ms=1000*reset,elapsed_ms=elapsed,
                   error=int(status['error']),completed=int(status['completed']),finite=finite)
            if r['error'] or not finite or r['completed']!=n:
                info['errors'].append(r.copy())
            if finite:
                d=np.linalg.norm((p-q)*1000,axis=1)
                r.update(mean_mm=d.mean(),p95_mm=np.quantile(d,.95),max_mm=d.max(),pin_mm=residual(p))
                frames[kind+str(n)]=p
            info['samples'].append(r)
            print(r,flush=True)
            if info['errors']:break
            t0=now()-elapsed/1000
        # A failed first tick invalidates later drift, but also record an
        # independent full-horizon attempt from the same cold estimate.
        if info['errors']:
            pool.start(obs,audit=mode!='raw')
            t0=now()
            s=pool.run.launch(25).result()
            info['full_retry']=dict(error=int(s['error']),completed=int(s['completed']),elapsed_ms=1000*(now()-t0))
            break
    from condition9 import crossings
    info['self_crossings']=crossings(q)
    info['truth_crossings']=crossings(truth)
    for r in info['samples']:
        p=frames.get(r['run']+str(r['ticks']))
        if p is not None:r['geometry']=diag(p,mesh,c)
    np.savez_compressed(path/'samples.npz',**frames)
    dump(path/'check.json',info)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name',choices=SAMPLES)
    p.add_argument('mode',choices=('truth','raw','conditioned'))
    a=p.parse_args()
    test(a.name,a.mode)
