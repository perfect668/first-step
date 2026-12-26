"""Closed-jaw geometry for the second approach, including missed grasps."""
import numpy as np
from lock6 import read


def details(q,T,edge):
    v = (q.astype(float)-T[:3,3])@T[:3,:3]*1000
    a,b = v[edge:edge+2]
    # Compare all six frames to the final closed slot. Only the last one is a capture.
    lo = np.array([-9.,-2.,-12.])
    hi = np.array([9.,2.,0.])
    dist = np.linalg.norm(v-v.clip(lo,hi),axis=1)
    i = int(dist.argmin())
    span = min(a[0],b[0])<=-8 and max(a[0],b[0])>=8
    rec = dict(edge=edge,spans_both=bool(span),nearest_id=i,vertex_distance_mm=float(dist[i]))
    if span:
        f = (np.array([-8.,8.])-a[0])/(b[0]-a[0])
        p = a+f[:,None]*(b-a)
        for j,name in enumerate(('minus','plus')):
            rec[name+'_y_mm'] = float(p[j,1])
            rec[name+'_z_mm'] = float(p[j,2])
        rec['margin_mm'] = float(np.min(np.minimum(p[:,1:]-lo[1:],hi[1:]-p[:,1:])))
        rec['both_in_closed_slot'] = rec['margin_mm']>=0.
    else:
        rec['both_in_closed_slot'] = False
    return rec


def trace(src,dest,case,mode):
    events = read(src/'events.json')
    chosen = next((e['selected'] for e in events if e['event']=='rescan'),None)
    closed = [e for e in events if e['event']=='close']
    if not chosen or len(closed)<2:
        return []
    c = closed[1]
    tick = int(c['tick'])
    sl = slice(tick-1445,tick-1439)
    assert sl.stop>sl.start>=0
    with np.load(src/'raw.npz') as z:
        values = {k:z[k][sl].copy() for k in ('q','tip','gap','tick')}
    np.testing.assert_array_equal(values['tick'],np.arange(tick-5,tick+1))
    np.savez_compressed(dest/'capture.npz',**values)
    results = []
    for i,t in enumerate(values['tick']):
        info = details(values['q'][i],values['tip'][i],chosen['i'])
        results.append(dict(case=case,group=mode,tick=int(t),offset=int(t)-tick,
                    aperture_mm=float(values['gap'][i])*1000,**info,
                    capture=c['method'] if t==tick else '',
                    bound=' '.join(map(str,c['ids'])) if t==tick else ''))
    return results
