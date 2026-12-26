"""Full trajectory shell vs static scene and strain around the actual contacts."""
import json
import ctypes as ct
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from geometry import load_scene
from assess import save


def depth(out,lib):
    raw = np.load(out/'raw.npz')
    q = np.ascontiguousarray(raw['q'],'f')
    ticks = raw['tick']
    f = np.ascontiguousarray(np.load(out/'mesh.npz')['faces'],np.int32)
    c = json.loads((out/'config.json').read_text())
    bed,dummy,_ = load_scene(c)
    fn = ct.CDLL(str(Path(lib).resolve())).depth
    fn.argtypes = [ct.c_int]*4+[ct.c_void_p]*5
    fn.restype = None
    groups,vals = {},{}
    for name,p in {**bed,**dummy}.items():
        eq = np.ascontiguousarray(ConvexHull(p).equations,'d')
        bounds = np.ascontiguousarray([p.min(0),p.max(0)],'d')
        a = np.empty((len(q),4),'d')
        fn(len(q),q.shape[1],len(f),len(eq),*[v.ctypes.data for v in (q,f,eq,bounds,a)])
        vals[name] = a
        group = 'body' if name.isdigit() else ('rail' if 'armrest' in name else name)
        groups.setdefault(group,[]).append(name)
    np.savez_compressed(out/'support_checks.npz',tick=ticks,**vals)
    report = {}
    for group,keys in groups.items():
        v = np.stack([vals[key] for key in keys],1)
        i,j = np.unravel_index(np.argmin(v[:,:,0]),v.shape[:2])
        gap = v[i,j,0]
        r = dict(min_plane_gap_mm=gap if gap<3.2 else None,tick=ticks[i] if gap<3.2 else None,
                 part=keys[j] if gap<3.2 else None,triangle=int(v[i,j,1]),
                 inside_frames=np.count_nonzero(v[:,:,2].sum(1)),thick_frames=np.count_nonzero(v[:,:,3].sum(1)),
                 thickness_proxy_mm=max(0.,2.-gap),mid_surface_depth_mm=max(0.,-gap))
        report[group] = r
        print(out.name,group,round(gap,4),r['inside_frames'],flush=True)
    save(out/'support.json',report)
    return report


def stretch(out):
    raw = np.load(out/'raw.npz')
    x = np.load(out/'mesh.npz')
    f = x['faces']
    ab = np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),1),axis=0)
    def lengths(q):
        return np.linalg.norm(q[:,ab[:,0]]-q[:,ab[:,1]],axis=2)
    base = lengths(x['rest'][None])[0]
    q = raw['q']
    ticks = raw['tick']
    peak,edge,p99 = [],[],[]
    for n in range(0,len(q),64):
        a = lengths(q[n:n+64])/base
        peak.extend(a.max(1))
        edge.extend(a.argmax(1))
        p99.extend(np.percentile(a,99,axis=1))
    np.savez_compressed(out/'strain.npz',tick=ticks,ratio=peak,edge=ab[edge],p99=p99)
    report = []
    events = json.loads((out/'events.json').read_text())
    starts = [e for e in events if e['event']=='close']
    ends = [e for e in events if e['event']=='release']
    for j,close in enumerate(starts):
        release = ends[j] if j<len(ends) else dict(tick=ticks[-1])
        mask = (ticks>=close['tick'])&(ticks<=release['tick'])
        i = np.argmax(np.where(mask,peak,-np.inf))
        row = dict(material_ids=close['ids'],start=close['tick'],end=release['tick'],peak_ratio=peak[i],
                   worst_tick=ticks[i],edge=ab[edge[i]],length_mm=peak[i]*base[edge[i]]*1000,
                   rest_mm=base[edge[i]]*1000,max_spatial_p99=max(np.array(p99)[mask]))
        report.append(row)
        print(out.name,'stretch',round(peak[i],3),ab[edge[i]],round(row['max_spatial_p99'],3),flush=True)
    save(out/'strain.json',report)
    return report


if __name__=='__main__':
    for root in sys.argv[2:]:
        stretch(Path(root))
        depth(Path(root),sys.argv[1])
