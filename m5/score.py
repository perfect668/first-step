"""M4 target + subregion masks and nearest-layer gap on 2 mm vertical rays."""
from pathlib import Path
import ctypes as ct
import numpy as np
import json
from geometry import load_scene
from assess import Region, target, save

PROTECTED = ('other_calf','right_thigh','left_thigh','trunk')


def regions(c):
    b = load_scene(c)[1]
    return {'right_calf':target(c,b),
            **{k:Region(c,b[n]) for k,n in zip(PROTECTED,('12','10','11','1'))},
            'face':Region(c,b['2'],(b['2'][:,0].min(),c['face_end_x']))}


class Rays:
    def __init__(self,lib):
        self.fn = ct.CDLL(str(Path(lib).resolve())).clearances
        self.fn.argtypes = [ct.c_int]*6+[ct.c_double]*3+[ct.c_void_p]*6
        self.fn.restype = None

    def project(self,q,f,r,gaps=False):
        xy = r.xy
        x,y = xy.min(0)
        j,i = np.rint((xy-[x,y])/r.pitch).astype(int).T
        ids = np.full((i.max()+1,j.max()+1),-1,np.int32)
        ids[i,j] = np.arange(len(xy))
        assert (ids>=0).sum()==len(xy)
        rays = np.ascontiguousarray(np.column_stack([xy,r.z]),'d')
        q,f = np.ascontiguousarray(q,'f'), np.ascontiguousarray(f,np.int32)
        count = np.empty(len(q),np.int32)
        dist = np.empty((len(q),len(xy)),'d') if gaps else None
        self.fn(len(q),q.shape[1],len(f),len(xy),ids.shape[1],ids.shape[0],
                x,y,r.pitch,*[a.ctypes.data for a in (q,f,ids,rays,count)],
                dist.ctypes.data if gaps else None)
        return count,dist


def measure(out,rays,rois=None,verify=True):
    c = json.loads((out/'config.json').read_text())
    rois = rois or regions(c)
    d = np.load(out/'raw.npz')
    states = json.loads((out/'states.json').read_text())
    f = np.load(out/'mesh.npz')['faces']
    tick = d['tick']
    index = np.array([state['tick']-tick[0] for state in states.values()])
    q = d['q']
    a = q[index]
    masks = dict(tick=tick[index],names=np.array(list(states)),faces=f,q=a)
    results = {k:{} for k in states}
    for key,r in rois.items():
        counts,dist = rays.project(a,f,r,True)
        mask = np.isfinite(dist)
        if verify:
            for i,p in enumerate(a):
                np.testing.assert_array_equal(r.check(p,f),mask[i])
        masks[key+'_xyz'] = np.column_stack([r.xy,r.z])
        masks[key+'_covered'] = mask
        if key=='right_calf':
            masks[key+'_gap_m'] = dist
        for i,name in enumerate(states):
            lost = np.count_nonzero(mask[0]&~mask[i])
            result = dict(total=len(r.z),covered=counts[i],fraction=counts[i]/len(r.z),
                          baseline_covered=counts[0],lost=lost,
                          exposed=lost/counts[0] if counts[0] else None)
            if counts[i] and key=='right_calf':
                med,p95 = np.percentile(dist[i,mask[i]]*1000,[50,95])
                result.update(median_mm=med,p95_mm=p95)
            results[name][key] = result
    for name,row in results.items():
        print(out.name,name,'coverage/exposure/face',round(row['right_calf']['fraction']*100,2),
              *[round(row[k]['exposed']*100,2) for k in PROTECTED],row['face']['covered'],flush=True)
    save(out/'scores.json',results)
    np.savez_compressed(out/'masks.npz',**masks)
    if verify:
        series,_ = rays.project(q,f,rois['right_calf'])
        assert np.array_equal(series[index],masks['right_calf_covered'].sum(1))
        np.savez_compressed(out/'coverage.npz',tick=tick,count=series,total=len(rois['right_calf'].xy))
    return results


if __name__=='__main__':
    import sys
    r = Rays(sys.argv[1])
    rois = regions(json.loads((Path(sys.argv[2])/'config.json').read_text()))
    for name in sys.argv[2:]:
        measure(Path(name),r,rois)
