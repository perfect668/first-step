"""Compare an intervention with its same-arm, same-placement control, by tick."""
import numpy as np
from pathlib import Path
from common9 import Z,N,load,read,dump,digest,KEYS,ARMS,sha,table
from clock7 import unpack

def segments(mask):
    flag=np.diff(np.r_[False,mask,False].astype('i'))
    return list(zip(np.flatnonzero(flag==1),np.flatnonzero(flag==-1)))

def compare(a,b,root=Z):
    key,g=a['key'],a['group']
    assert key==b['key'] and g==b['group']
    paths=[root/t/key/g for t in ('normal','disturb')]
    config=read(N/'protocol9.json')
    push=read(paths[1]/'push.json')
    assert not read(paths[0]/'push.json')['enabled'] and push['enabled']
    assert push['spec']==config['perturb']
    ma,mb=[load(p/'motion.npz') for p in paths]
    h=[read(p/'q120.json')['raw_sha256'] for p in paths]
    base=dict(key=key,group=g,normal=a['passed'],disturb=b['passed'],change=b['passed']-a['passed'],
          reached=int(push['at_progress']),applied=int(push['initiated']),finished=int(push['complete']),
          pushed_ticks=len(push['trace']),normal_last=a['last_tick'],disturb_last=b['last_tick'],
          same_trajectory=int(h[0]==h[1] and all(np.array_equal(ma[k],mb[k]) for k in ('j','gap','tick'))))
    assert a['initial']==b['initial']
    for state in ['S1','S2']:
        x,y=[u[state+'_pct'] for u in [a,b]]
        base[state+'_delta_pp']=y-x if x is not None and y is not None else None
    if not push['initiated']:
        base['status']='no_actual_pinch' if push['at_progress'] else 'stopped_before_progress'
        assert base['same_trajectory'],(key,g,'unexpected change before intervention')
        return base,{}
    ids=push['spec']['ids']
    st=push['trace'][0]['tick']-1
    assert st==2130+5*push['spec']['after_controls']
    assert push['trace'][-1]['tick']==st+len(push['trace'])
    start=st-1440
    last=min(len(ma['tick']),len(mb['tick']))-1
    assert last>start
    for k in ('j','gap','tick','ids','phase','tip'):
        np.testing.assert_array_equal(ma[k][:start+1],mb[k][:start+1])
    q0,q1=[unpack(p/'q120.zst') for p in paths]
    np.testing.assert_array_equal(q0[:start+1],q1[:start+1])
    assert np.all(ma['count'][start]>0) and not np.intersect1d(ma['ids'][start],ids).size
    start_sha=digest(q0[:start+1],ma['j'][:start+1],ma['gap'][:start+1])
    use=slice(start,last+1)
    dt=ma['tick'][use]-st
    t=dt+st
    assert dt[0]==0 and np.all(np.diff(dt)==1)
    diff=1000*np.linalg.norm(q1[use]-q0[use],axis=-1)
    patch=diff[:,ids].mean(axis=1)
    avg=diff.mean(1)
    hand=1000*np.linalg.norm(mb['tip'][use,:3,3]-ma['tip'][use,:3,3],axis=-1)
    x,y=[load(p/'coverage.npz')['count'][use].astype(float)/94. for p in paths]
    a,b=[q[use][:,ids] for q in [q0,q1]]
    axial=1000*((b-a)@np.asarray(push['spec']['axis'])).mean(axis=1)
    z=1000*((b-b[0])@np.asarray(push['spec']['axis'])).mean(axis=1)
    mask=patch>config['error_link']['threshold_m']*1000
    ivals=segments(mask)
    end=len(push['trace'])
    assert end<len(t)
    f=np.array([r['load_N'] for r in push['trace']])
    base.update(status='full' if push['complete'] else 'partial',origin_tick=st,overlap_s=dt[-1]/120,
        pre_sha=start_sha,travel_mm=push['trace'][-1]['stroke']*1000,
        impulse_Ns=f.sum()/120.,max_load_N=f.sum(1).max(),hem_move_mm=z[end],hem_extra_z_mm=axial[end],
        hem_error_at_end_mm=patch[end],peak_hem_mm=patch.max(),peak_tick=t[patch.argmax()],
        mean_hem_mm=patch[1:].mean(),mean_mesh_mm=avg[1:].mean(),peak_mesh_mm=avg.max(),
        integrated_hem_mm_s=patch[1:].sum(dtype=np.float64)/120.,fraction_gt10=float(mask[1:].mean()),
        held_gt10_s=mask.sum()/120.,longest_gt10_s=max((j-i for i,j in ivals),default=0)/120.,
        last_gt10_tick=int(t[ivals[-1][1]-1]) if ivals else None,above_at_cut=int(mask[-1]),
        peak_hand_mm=hand.max(),peak_abs_calf_pp=np.abs(y-x).max(),mae_calf_pp=np.abs(y-x).mean(),
        final_calf_delta_pp=y[-1]-x[-1])
    records=dict(tick=t,patch=patch,mean=avg,tip=hand,axial=axial,z=z,
        normal_pct=x,disturb_pct=y,load=f,stroke=[r['stroke'] for r in push['trace']])
    return base,records

def run(root=Z):
    dest=root/'measures/impact'
    dest.mkdir(exist_ok=True,parents=True)
    for key in KEYS:
        for g in ARMS:
            name=key+'_'+g
            path=dest/(name+'.json')
            if path.is_file():continue
            items=[root/'measures'/r/key/g/'report.json' for r in ('normal','disturb')]
            if not all(p.is_file() for p in items):continue
            base,series=compare(*(read(p)['episode'] for p in items),root=root)
            if series:np.savez_compressed(dest/(name+'.npz'),**series)
            dump(path,base)
            print('PUSH',name,base['status'],base['change'],flush=True)

if __name__=='__main__':run()
