"""Paired cuts through the requested material edge at the original closing pose.

Post-processing only. The estimated points are from the unmodified q_used at
close, before categorisation by the probe. There is no new capture decision.
"""
from pathlib import Path
import numpy as np
from common9 import read,sha,table,Z,dump

def section(edge,x):
    # Endpoints are [X, Y, Z] in mm. Never extrapolate a short segment.
    a,b=edge
    dx=b[0]-a[0]
    if dx==0:return None,None
    k=(x-a[0])/dx
    if not 0<=k<=1:return None,None
    p=a+k*(b-a)
    assert abs(p[0]-x)<1.e-8
    return -float(p[2]),float(p[1])

def rows_for(root,episodes,closes):
    by={(r['key'],r['group']):r for r in episodes}
    last=None
    for c in closes:
        key,g,n,t=(c[k] for k in ('key','group','grasp','tick'))
        p=root/key/g
        if p!=last:
            last=p
            assert sha(p/'complete.json')==by[key,g]['proof']
            complete=read(p/'complete.json')
            def archive(file,fields):
                assert sha(p/file)==complete['files'][file]
                with np.load(p/file,allow_pickle=False) as z:return {k:z[k] for k in fields}
            raw=archive('frames.npz',('q','tip','tick'))
            pred=archive('estimate.npz',('used','tip','tick'))
        i,=np.flatnonzero(raw['tick']==t)
        j,=np.flatnonzero(pred['tick']==t)
        tip=raw['tip'][i]
        np.testing.assert_array_equal(tip,pred['tip'][j])
        def local(q):
            return (q[c['edge']].astype('d')-tip[:3,3])@tip[:3,:3]*1000.
        a,b=local(raw['q'][i]),local(pred['used'][j])
        assert np.isfinite([a,b]).all()
        row=dict(key=key,group=g,grasp=n,tick=t,edge=' '.join(map(str,c['edge'])))
        for tag,edge in [('measured',a),('estimate',b)]:
            for v,point in enumerate(edge):
                for name,val in zip('xyz',point):row[f'{tag}_{v}_{name}']=float(val)
            for name,x in [('minus',-8.),('center',0.),('plus',8.)]:
                d,y=section(edge,x)
                row[f'{tag}_{name}_depth']=d
                row[f'{tag}_{name}_y']=y
            lo=row[tag+'_minus_depth']
            hi=row[tag+'_plus_depth']
            span=lo is not None and hi is not None
            assert span==(c['insert_mm' if tag=='measured' else 'est_insert_mm'] is not None)
            if span:
                assert abs(min(lo,hi)-c['insert_mm' if tag=='measured' else 'est_insert_mm'])<1.e-7
        yield row

def run(root,episodes,closes,dest):
    assert section(np.array([[9.,1.,-2.],[-7.,3.,-4.]]),1.)==(3.,2.)
    assert section(np.array([[9.,1.,-2.],[-7.,3.,-4.]]),-8.)==(None,None)
    data=list(rows_for(root,episodes,closes))
    out=dest/'slots.csv'
    table(out,data)
    dump(dest/'slots.json',dict(n=len(data),source=sha(__file__),sha256=sha(out),
        x_mm=[-8,0,8],depth='-tool Z, mm',y='tool Y, mm',endpoints='tool XYZ, mm',
        estimate='q_used at physical closure, before verification'))
    print('Measured and estimated material cuts',len(data),'closures')

if __name__=='__main__':
    s=Z/'summary'
    run(Z/'formal',read(s/'episodes.json'),read(s/'closes.json'),s/'online')
