"""Post-execution geometry for M9.1 and M9.2. Never imported by the controller."""
from pathlib import Path
import numpy as np
from common9 import read,load,sha,digest,dump,Z
from grip9 import tools,obstacles,compare,angle,direction,lines
from motion import tf
from regrasp import aim
import policy

def pick(item):
    return {k:(np.asarray(v,dtype=float) if k in ('R','t','p','normal','inward') else v)
            for k,v in item.items()}

def frame_error(gt,i,foot,row):
    a=direction(gt,i,foot)
    e=1000*(row['p']-a['p'])
    return dict(mid_mm=np.linalg.norm(e),x_mm=e[0],y_mm=e[1],z_mm=e[2],
          normal_deg=angle(a['normal'],row['normal']),tangent_deg=angle(a['t'],row['t']))

def parts(d,pre,res):
    res.update({pre+'_'+k:v for k,v in d.items() if k not in ('edge','next')})

def encoded(seq):return ' '.join(map(str,seq))

def stats(p,foot=False,fit=False,geometry=None):
    ctrl=read(p/'observer.json')
    events=read(p/'events.json')
    v,m=load(p/'frames.npz'),load(p/'estimate.npz')
    config,mesh,guard=tools()
    faces=mesh['faces']
    obs=[r for r in ctrl if r['event']=='observation']
    scans=[r for r in ctrl if r['event']==('rescan' if foot else 'scan')]
    assert len(scans)<=1
    if foot and not scans:return None
    t=scans[0]['tick'] if scans else 1440
    def at(t):
        j=(t-1440)//5
        assert v['tick'][j]==t
        return v['q'][j],v['tip'][j]
    def belief(t):
        j,=np.flatnonzero(m['tick']==t)
        assert obs[j]['tick']==t and obs[j]['used_hash']==digest(m['used'][j])
        return m['used'][j]
    gt,T=at(t)
    est=belief(t)
    if scans:chosen,options=scans[0]['selected'],scans[0]['candidates']
    else:
        chosen=None
        choose=policy.near_plan
        if fit:
            from localfit9 import fitted
            choose=fitted
        options=choose(est,mesh,config['target'])
        for opt in options:opt['blocked']=obstacles(guard,opt,False,est,faces)
    out=dict(scan_tick=t,found=int(chosen is not None),candidates=len(options),
           tested=sum('blocked' in a for a in options),rejected=sum(bool(a.get('blocked')) for a in options),
           no_geometric_option=int(not len(options)),start_q=digest(gt),scan_est=digest(est),
           scan_rgb=next(e['rgb'] for e in obs if e['tick']==t))
    # Report every entry test actually made, including the rejected ones.
    tests=[]
    for opt in options:
        if 'blocked' not in opt:continue
        a=pick(opt)
        at_truth=obstacles(guard,a,foot,gt,faces)
        at_est=obstacles(guard,a,foot,est,faces)
        assert bool(at_est)==bool(a['blocked'])
        tests.append(dict(i=int(a['i']),angle=a['angle'],blocked=int(bool(at_est)),
                   truth_blocked=int(bool(at_truth)),rejected=a.get('rejected',''),
                   obstacle='|'.join('+'.join(pair) for pair in at_truth)))
    if geometry is not None:geometry.update(tests=tests)
    out['tested_truth_blocked']=sum(r['truth_blocked'] for r in tests)
    actual=[e for e in events if e['event']=='close' and e['tick']>t]
    estimates=[e for e in ctrl if e['event']=='estimated_close' and e['tick']>t]
    assert len(estimates)==len(actual)
    out.update(closed=int(bool(actual)),bound=int(bool(actual and actual[0]['ids'])))
    stop=[e for e in ctrl if e['event']=='stopped' and not actual]
    out['stop']=' '.join(stop[0]['reason'].split()) if stop else ''
    if chosen is None:
        assert not actual
        return out
    row=pick(chosen if foot else next(o for o in options if o['i']==chosen))
    i=int(row['i'])
    ids=[i,i+(1 if foot else 31)]
    truth=obstacles(guard,row,foot,gt,faces)
    estimate=obstacles(guard,row,foot,est,faces)
    out.update(edge=i,adjacent=ids[1],angle=row['angle'],blocked=int(bool(estimate)),
               truth_blocked=int(bool(truth)),truth_parts='|'.join('+'.join(h) for h in truth))
    assert not out['blocked']
    parts(compare(gt,est,i,foot),'scan_mesh',out)
    parts(frame_error(gt,i,foot,row),'scan',out)
    tracks=[e for e in ctrl if e['event']==('retarget' if foot else 'aim')]
    def array(t,row):
        a=at(t)[0].astype('d')
        ids=[i,i+(1 if foot else 31),i+(-30 if foot else 1)]
        return dict(tick=t,ids=ids,actual=a[ids],estimate=belief(t)[ids],
                     measured={k:row[k] for k in ('p','t','normal','inward','R')})
    if geometry is not None:geometry.update(scan=array(t,row),tracking=[])
    for tr in tracks:
        k=tr['tick']
        b=pick(tr['measurement'])
        assert int(b['i'])==i
        parts(compare(at(k)[0],belief(k),i,foot),'track_mesh',out)
        parts(frame_error(at(k)[0],i,foot,b),'track',out)
        out['track_tick']=k
        if geometry is not None:geometry['tracking'].append(array(k,b))
    a=load(p/'intersections.npz')
    limit=actual[0]['tick'] if actual else int(a['tick'][-1])
    bad=np.where((a['first_face']>=0).any(1)&(a['tick']>t)&(a['tick']<=limit))[0]
    out.update(hit_ticks=len(bad),first_hit=int(a['tick'][bad[0]]) if len(bad) else '')
    if not actual:return out
    h,s=actual[0],estimates[0]
    t=h['tick']
    assert s['tick']==t and len(tracks)
    close_obs=next(e for e in obs if e['tick']==t)
    assert len(close_obs['rgb'])==64 and close_obs['context'].endswith('_measurement')
    gt,T=at(t);est=belief(t)
    out.update(close_tick=t,close_rgb=close_obs['rgb'],predicted=int(bool(s['ids'])),
          true_ids=encoded(h['ids']),est_ids=encoded(s['ids']),method=h['method'],est_method=s['method'],
          same_ids=int(s['ids']==h['ids']),both_selected=int(h['ids']==ids),vertex=int(h['method']=='vertex'))
    parts(compare(gt,est,i,foot),'close',out)
    parts(frame_error(gt,i,foot,b),'aim_to_close',out)
    raw=lines(gt,faces,T,ids)
    guess=lines(est,faces,T,ids)
    for tag,measure in [('true',raw),('est',guess)]:
        for k in ('depth','normal','axis'):out[tag+'_'+k+'_mm']=measure['mid_'+k+'_mm']
        for k in ('spans','span_mm','depth_minus_mm','depth_plus_mm','y_minus_mm','y_plus_mm',
                  'margin_mm','inside','occluded'):
            if k in measure:out[tag+'_'+k]=measure[k]
        if measure['spans']:
            out[tag+'_shallow_mm']=min(measure['depth_minus_mm'],measure['depth_plus_mm'])
            out[tag+'_max_offset_mm']=max(abs(measure['y_minus_mm']),abs(measure['y_plus_mm']))
    out.update(depth_error_mm=guess['mid_depth_mm']-raw['mid_depth_mm'],
               normal_error_mm=guess['mid_normal_mm']-raw['mid_normal_mm'])
    if geometry is not None:
        geometry['closed']=dict(tick=t,tip=T,actual=gt[ids],estimate=est[ids],capture=h,inferred=s,
                             rgb=close_obs['rgb'],raw=close_obs['raw_hash'],used=close_obs['used_hash'])
    return out
