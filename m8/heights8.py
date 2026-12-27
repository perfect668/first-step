"""Read-only, NumPy-only explanation of right-calf coverage errors at the saved states.

Reuse existing predictions. A 2-D footprint can cover a sample while the
highest intersection is below the mannequin. Separate this case from no
intersection. Verify the signs against M5's original packed masks.
"""
import csv, argparse
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def height(q,faces,pts):
    # Signed height of the highest triangle relative to each fixed mannequin sample.
    # This is NOT a penetration test on a closed body.
    t=q[faces].astype(np.float64)
    xy=pts[:,:2]
    high=np.full(len(pts),-np.inf)
    lo,hi=t[:,:,:2].min(1),t[:,:,:2].max(1)
    use=np.flatnonzero(((hi>=xy.min(0))&(lo<=xy.max(0))).all(1))
    px,py=xy.T
    for i in use:
        a,b,c=t[i]
        delta1=b-a
        delta2=c-a
        det=delta1[0]*delta2[1]-delta1[1]*delta2[0]
        if abs(det)<1.e-13:continue
        # A small loose bounding box, followed by the actual M5 point-in-triangle tolerance.
        sub=np.flatnonzero((px>lo[i,0]-.00001)&(px<hi[i,0]+.00001)&(py>lo[i,1]-.00001)&(py<hi[i,1]+.00001))
        if not sub.size:continue
        dx,dy=px[sub]-a[0],py[sub]-a[1]
        s=(dx*delta2[1]-dy*delta2[0])/det
        u=(dy*delta1[0]-dx*delta1[1])/det
        ok=(s>=-1.e-9)&(u>=-1.e-9)&(s+u<=1+1.e-9)
        j=sub[ok]
        z=a[2]+s[ok]*delta1[2]+u[ok]*delta2[2]
        high[j]=np.maximum(high[j],z-pts[j,2])
    return high*1000.

def diagnose(base):
    with np.load(HERE.parent/'m7/evidence/regions.npz') as areas:
        pts=areas['right_calf_xyz']
        faces=areas['faces']
    with np.load(base/'checkpoints.npz') as data:
        z={k:data[k] for k in data if k in {'episode','tick','state','truth_mesh','rgb_mesh',
                                            'truth_right_calf','rgb_right_calf'}}
    with (base/'threshold_cases.csv').open(encoding='utf8',newline='') as f:
        index={(int(r['idx']),r['state']):r for r in csv.DictReader(f)
               if r['method']=='rgb' and r['region']=='right_calf'}
    records=[]
    for j,(idx,tick,state) in enumerate(zip(z['episode'],z['tick'],z['state'])):
        key=index[idx,state]
        assert int(key['tick'])==tick
        h={}
        for mode in ['truth','rgb']:
            val=height(z[mode+'_mesh'][j],faces,pts)
            covered=np.unpackbits(z[mode+'_right_calf'][j])[:len(pts)].astype(bool)
            np.testing.assert_array_equal(val>=0,covered)
            h[mode]=val
        a,b=h['truth'],h['rgb']
        lost=(a>=0)&(b<0)
        gained=(a<0)&(b>=0)
        below=lost&np.isfinite(b)
        rec=dict(episode=key['episode'],state=str(state),tick=int(tick),flip=int(key['flip']),samples=len(pts),
                 truth=int((a>=0).sum()),rgb=int((b>=0).sum()),miss=int(lost.sum()),
                 miss_below=int(below.sum()),miss_no_xy=int((lost&~np.isfinite(b)).sum()),
                 extra=int(gained.sum()),extra_truth_below=int((gained&np.isfinite(a)).sum()),
                 extra_truth_no_xy=int((gained&~np.isfinite(a)).sum()))
        assert rec['truth']-rec['miss']+rec['extra']==rec['rgb']
        for prefix,values in [('shortfall',-b[below]),('truth_height',a[below])]:
            for quantile in [5,50,95,100]:
                rec[f'{prefix}_p{quantile}_mm']=f'{np.percentile(values,quantile):.6f}' if len(values) else ''
        records.append(rec)
    return records

def check(base,dest,write=False):
    records=diagnose(base)
    if write:
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(records)
    with dest.open(encoding='utf8',newline='') as f:
        saved=list(csv.DictReader(f))
    assert len(records)==len(saved)
    for a,b in zip(records,saved):
        for k,v in a.items():
            if k.endswith('_mm') and v:assert abs(float(v)-float(b[k]))<.00001
            else:assert str(v)==b[k],(a['episode'],k,v,b[k])
    print('HEIGHTS_OK',len(records),'states, truth + RGB,',records[0]['samples'],'samples per mask')
    return records

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=HERE/'evidence/comparison')
    p.add_argument('--dest',type=Path,default=HERE/'evidence/figures/heights.csv')
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    for rec in check(args.base,args.dest,args.write):
        if rec['flip']:print(rec)
