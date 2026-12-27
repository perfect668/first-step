"""Numerical checks and paired frame measurements. No new physical trajectory."""
import numpy as np
from localfit9 import S,stitch,stripfit,projected,select,fitted

def design():
    s,j=np.meshgrid(S,[0.,1.],indexing='ij')
    return np.stack([np.ones_like(s),s,j,j*(s+.5)],2).reshape(-1,4)

def equations():
    rng=np.random.default_rng(2026122801)
    x=design()
    err=0.
    for i in range(64):
        co=rng.normal(size=(4,3))*np.array([[.8],[.03],[.03],[.004]])
        a=(x@co).reshape(6,2,3)
        if i%2:a+=rng.normal(scale=.004,size=a.shape)
        ref=np.linalg.lstsq(x,a.reshape(-1,3),rcond=None)[0]
        got=np.stack(stripfit(a))
        err=max(err,float(abs(ref[:3]-got).max()))
    assert err<1e-12 and stripfit(np.zeros((6,2,3))) is None
    assert stitch(31) is None and stitch(59*31) is None and stitch(45*31)[-1,1]==48*31+1
    q=np.zeros((1891,3))
    assert projected(q,31) is q and projected(q,1395) is q
    return err

def identity():
    from common9 import nominal,digest
    import control9,policy,regrasp
    from localfit9 import controller,fit_worker
    c,m=nominal()
    x,y=np.meshgrid(np.arange(61),np.arange(31),indexing='ij')
    # Exactly affine tilted surface in view of the near scan.
    flat=np.column_stack([.03*x.ravel()-.80,.03*y.ravel()-.35,.72+.014*y.ravel()])
    flat.setflags(write=False)
    before=digest(flat)
    old=policy.near_plan
    saved=(policy.first_pick,policy.full,regrasp.cover,control9.capture,control9.drive)
    with select(False):
        assert old is policy.near_plan
        off=old(flat,m,c['target'])
    with select(True):
        assert policy.near_plan is fitted
        on=policy.near_plan(flat,m,c['target'])
        for i in [31,1395,1829]:
            r=policy.near_plan(flat,m,c['target'],True,i)[0]
            a=old(flat,m,c['target'],True,i)[0]
            for k in r:np.testing.assert_allclose(r[k],a[k],atol=1e-12,rtol=0)
        assert saved==(policy.first_pick,policy.full,regrasp.cover,control9.capture,control9.drive)
    with controller(False):assert control9.drive is saved[-1]
    with controller(True):assert control9.drive is fit_worker
    assert policy.near_plan is old and control9.drive is saved[-1]
    assert before==digest(flat)
    assert len(off)>1 and [a['i'] for a in off]==[b['i'] for b in on]
    for a,b in zip(off,on):
        for k in a:np.testing.assert_allclose(a[k],b[k],atol=1e-12,rtol=0)
    return len(on)

def measure(target):
    from common9 import nominal,load,read,sha,digest,dump,table,N,Z
    from branch9 import path,KEYS
    from pinlog9 import frame_error,pick
    import policy
    rec=[];proof=[]
    c,mesh=nominal()
    for key in KEYS:
        p=path('first',key,'RGB')
        ev=read(p/'observer.json')
        scan=next((e for e in ev if e['event']=='scan'),None)
        if scan is None:continue
        i=scan['selected']
        obs=load(p/'estimate.npz')
        data=load(p/'frames.npz')
        used=[(scan['tick'],next(r for r in scan['candidates'] if r['i']==i))]
        used += [(r['tick'],r['measurement']) for r in ev if r['event']=='aim']
        for n,(tick,row) in enumerate(used):
            j,=np.flatnonzero(obs['tick']==tick)
            q=obs['used'][j]
            q.setflags(write=False)
            h=digest(q)
            actual=data['q'][(tick-1440)//5]
            assert obs['rgb'][j] and data['tick'][(tick-1440)//5]==tick
            with select(False):base=policy.near_plan(q,mesh,c['target'],True,i)[0]
            for k,v in base.items():np.testing.assert_array_equal(v,row[k])
            with select(True):new=policy.near_plan(q,mesh,c['target'],True,i)[0]
            assert h==digest(q)
            rec.append(dict(key=key,tick=tick,step=n,final=int(n==len(used)-1),edge=i,
                   **{'old_'+k:v for k,v in frame_error(actual,i,False,base).items()},
                   **{'fit_'+k:v for k,v in frame_error(actual,i,False,new).items()}))
            proof.append(dict(key=key,tick=tick,edge=i,rgb=obs['rgb'][j],digest=h,
                    patch=q[stitch(i)],gt=actual[[i,i+31,i+1]],receipt=sha(p/'complete.json')))
    target.mkdir(exist_ok=True,parents=True)
    table(target/'alignment_dev.csv',rec)
    dump(target/'alignment_dev.json',dict(implementation=sha(N/'localfit9.py'),
         formal=sha(Z/'freeze.json'),stencil=S,observations=proof))
    for stage,sub in [('all',rec),('last',[r for r in rec if r['final']])]:
        print(stage,len(sub),flush=True)
        for name in ('mid_mm','tangent_deg','normal_deg'):
            print(name,*[round(float(np.median([r[a+'_'+name] for r in sub])),4) for a in ['old','fit']],
                  'better',sum(r['fit_'+name]<r['old_'+name] for r in sub),flush=True)

if __name__=='__main__':
    import sys
    err=equations()
    print('Least squares check',err)
    if '--light' not in sys.argv:
        n=identity()
        print('Affine candidates, original switches and immutable input verified',n)
        if '--profile' in sys.argv:
            from common9 import Z
            measure(Z/'revision/validation')
