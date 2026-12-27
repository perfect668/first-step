"""Post-run counterpart of M5 scans, pad entry and two-sample closure tests."""
from functools import lru_cache
import numpy as np
from common9 import read,load,nominal,dump
from motion import OPEN,CLOSED,tf,unit,Kinematics
from screen import Entry
from pinch import LINES,unblocked
from policy import near_plan
from regrasp import observe_edge,aim

@lru_cache(1)
def tools():
    c,m=nominal()
    kin=Kinematics(c)
    return c,m,Entry(c,kin)

def angle(a,b):return float(np.degrees(np.arccos(np.clip(a@b,-1,1))))
def direction(q,i,foot):
    x=q.astype('d',copy=False)
    if foot:return observe_edge(x,i,-42.)
    a,b=x[i],x[i+31]
    t=unit(b-a)
    n=unit(np.cross(t,x[i+1]-a))
    return dict(i=i,p=(a+b)/2,t=t,normal=n)

def compare(gt,x,i,foot):
    a,b=direction(gt,i,foot),direction(x,i,foot)
    err=1000*(b['p']-a['p'])
    return dict(edge=i,next=i+(1 if foot else 31),mid_mm=float(np.linalg.norm(err)),
           x_mm=err[0],y_mm=err[1],z_mm=err[2],normal_deg=angle(a['normal'],b['normal']),
           tangent_deg=angle(a['t'],b['t']))

def lines(q,faces,T,ids):
    v=(q-T[:3,3])@T[:3,:3]
    a,b=v[ids]
    mm=v[ids]*1000
    half=mm.mean(0)
    info=dict(mid_normal_mm=half[1],mid_depth_mm=-half[2],mid_axis_mm=half[0],
              span_mm=abs(mm[1,0]-mm[0,0]),
              spans=int(min(a[0],b[0])<=LINES[0] and max(a[0],b[0])>=LINES[1]))
    if not info['spans']:return info
    alpha=(LINES-a[0])/(b[0]-a[0])
    x=a+(b-a)*alpha[:,None]
    y=x[:,1]*1000;d=-x[:,2]*1000
    gap=min(2.-abs(y).max(),d.min(),12.-d.max())
    info.update(y_minus_mm=y[0],y_plus_mm=y[1],depth_minus_mm=d[0],depth_plus_mm=d[1],
           margin_mm=gap,inside=int(gap>=0),occluded=int(not unblocked(v,faces,x)))
    return info

def obstacles(guard,row,foot,q,faces):
    if foot:
        T=aim(row)
        axis=T[:3,2]
        gap=.010
    else:
        rot=row['R']
        T=tf(row['p']+rot[:,2]*.00065,rot)
        axis=np.array([0.,1.,0.])
        gap=OPEN
    return guard.test(T,axis,gap,q,faces)

def assess(p,motion=None,observations=None):
    v=load(p/'frames.npz') if motion is None else motion
    a=load(p/'estimate.npz') if observations is None else observations
    events=read(p/'events.json')
    ctrl=read(p/'observer.json')
    c,mesh,guard=tools()
    hits=read(p/'audit.json')['hits']
    def actual(t):
        j=(t-1440)//5
        assert v['tick'][j]==t
        return v['q'][j],v['tip'][j]
    def belief(t):
        j,=np.flatnonzero(a['tick']==t)
        return a['used'][j]
    picks=[e for e in events if e['event']=='close']
    estimates=[e for e in ctrl if e['event']=='estimated_close']
    assert len(picks)==len(estimates)
    scans=[]
    for foot in (False,True):
        rec=next((r for r in ctrl if r['event']==('rescan' if foot else 'scan')),None)
        if rec is None and foot:break
        t=rec['tick'] if rec else 1440
        gt,_=actual(t)
        est=belief(t)
        if not rec:
            # M5 first_pick stops before emitting a scan when no option passes.
            candidates=near_plan(est,mesh,c['target'])
            for r in candidates:r['blocked']=obstacles(guard,r,False,est,mesh['faces'])
            rec=dict(selected=None,candidates=candidates)
        options=rec['candidates']
        choice=rec['selected']
        row=dict(grasp=1+int(foot),scan_tick=t,candidates=len(options),found=int(choice is not None),
                 rejected_by_guard=sum(bool(r.get('blocked')) for r in options),
                 predicted_any_blocked=int(any(bool(r.get('blocked')) for r in options)))
        scans.append(row)
        if choice is None:continue
        item=choice if foot else next(r for r in options if r['i']==choice)
        item={k:(np.asarray(x) if k in ('R','p') else x) for k,x in item.items()}
        i=int(item['i'])
        ids=[i,i+(1 if foot else 31)]
        at=obstacles(guard,item,foot,gt,mesh['faces'])
        expected=obstacles(guard,item,foot,est,mesh['faces'])
        row.update(compare(gt,est,i,foot),angle=item['angle'],blocked_on_truth=int(bool(at)),
              truth_obstacles='|'.join('+'.join(a) for a in at),
              blocked_on_est=int(bool(expected)))
        row['during_entry_hit']=int(any(any(name in h['phases'] for name in
             (('reorient','reach_fold','insert','refine','reclose') if foot else
              ('lower','approach','align','narrow','close'))) for h in hits))
        tracks=[r for r in ctrl if r['event']==('retarget' if foot else 'aim')]
        if tracks:
            tk=tracks[-1]['tick']
            last=compare(actual(tk)[0],belief(tk),i,foot)
            row.update(track_tick=tk,track_mid_mm=last['mid_mm'],track_normal_deg=last['normal_deg'])
        if len(picks)<=int(foot):continue
        hit,est_close=picks[int(foot)],estimates[int(foot)]
        t=hit['tick']
        assert t==est_close['tick']
        gt,T=actual(t)
        est=belief(t)
        measured=compare(gt,est,i,foot)
        row.update(close_tick=t,actual=int(bool(hit['ids'])),estimated=int(bool(est_close['ids'])),
             true_ids=' '.join(map(str,hit['ids'])),est_ids=' '.join(map(str,est_close['ids'])),
             same_ids=int(hit['ids']==est_close['ids']),true_method=hit['method'],est_method=est_close['method'],
             close_mid_mm=measured['mid_mm'],close_normal_deg=measured['normal_deg'],
             close_tangent_deg=measured['tangent_deg'])
        if row['same_ids'] and row['actual']:
            row['local_error_mm']=np.linalg.norm(np.array(hit['local_m'])-est_close['local_m'],axis=1).mean()*1000
        true=lines(gt,mesh['faces'],T,ids)
        guess=lines(est,mesh['faces'],T,ids)
        row['depth_error_mm']=guess['mid_depth_mm']-true['mid_depth_mm']
        row['normal_error_mm']=guess['mid_normal_mm']-true['mid_normal_mm']
        for label,stats in [('true',true),('est',guess)]:
            row.update({label+'_'+k:v for k,v in stats.items()})
    return scans
