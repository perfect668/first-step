"""Explain the penetration of the selected hem into the original pad window.

This is a scoring-only identity at two archived ticks. The estimated point is
never sent back to the controller. Depth here means insertion along minus tool Z,
not camera depth, and is distinct from penetration through the manikin.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import numpy as np
from common9 import Z,read,load,sha,dump,table
from evaluate93 import select,GROUPS
from bench93 import contact,edge_metrics

def analyse(p,rec,closes):
    assert rec['proof']==sha(p/'complete.json')
    observed=read(p/'observer.json')
    data=load(p/'frames.npz')
    est=load(p/'estimate.npz')
    result=[]
    for c in closes:
        n,t=c['grasp'],c['tick']
        assert c['group']==rec['group'] and c['key']==rec['key']
        last=select(observed,'aim' if n==1 else 'retarget')[-1]
        aim=last['measurement']
        before=int(last['tick'])
        assert before==t-(10 if n==1 else 5)
        track=(before-1440)//5
        close=(t-1440)//5
        j=est['tick'].searchsorted(before)
        assert est['tick'][j]==data['tick'][track]==before and data['tick'][close]==t
        edge=np.array(c['edge'],int)
        assert aim['i']==edge[0] and edge[1]-edge[0]==(31 if n==1 else 1)
        tool=data['tip'][close]
        R=tool[:3,:3]
        pos=tool[:3,3]
        def mid(q):return q[edge].astype('d').mean(axis=0)
        x=mid(est['used'][j])
        np.testing.assert_allclose(x,aim['p'],rtol=0,atol=1.e-10)
        u=mid(data['q'][track])
        v=mid(data['q'][close])
        target=.23 if n==1 else .40
        direction=np.asarray(aim['R'])[:,2]
        goal=x+direction*target/1000
        if n==1:np.testing.assert_allclose(goal,np.array(last['goal'])[:3,3],rtol=0,atol=1.e-10)
        command=(goal-x)@R*1000
        tracking=(pos-goal)@R*1000
        vision=(x-u)@R*1000
        flow=(u-v)@R*1000
        total=(pos-v)@R*1000
        np.testing.assert_allclose(total,command+tracking+vision+flow,rtol=0,atol=1.e-9)
        assert np.linalg.norm(tracking)<.00011
        expected=edge_metrics(est['used'][j],data['q'][track],edge,tool)
        np.testing.assert_allclose(vision,[expected['tangent'],expected['normal'],expected['approach']],atol=1.e-9)
        gap=contact(data['q'][close],edge,tool)
        assert gap['span']==c['span']
        depths=c['actual_depth_mm']
        actual_min=min(depths) if depths else None
        if gap['span']:
            assert abs(gap['min_mm']-c['insert_mm'])<1.e-7
            if c['actual_method']=='linear_edge' and c['input_edge_bound']:
                assert abs(gap['min_mm']-actual_min)<1.e-5
        duration=(t-before)/120
        row=dict(key=rec['key'],group=rec['group'],grasp=n,track_tick=before,tick=t,interval_s=duration,
            edge=' '.join(map(str,edge)),actual_method=c['actual_method'],actual=int(c['actual']),
            input_edge_bound=c['input_edge_bound'],bound_depth_mm=actual_min,span=gap['span'],
            script_mm=target,command_z=command[2],ik_z=tracking[2],visual_z=vision[2],
            movement_z=flow[2],mid_depth_mm=total[2],
            pad_min_minus_mid_mm=gap['min_mm']-total[2] if gap['span'] else None,
            pad_min_mm=c['insert_mm'],pad_max_mm=c['upper_mm'],max_normal_mm=c['abs_slot_mm'],
            margin_mm=c['margin_mm'],command_y=command[1],ik_y=tracking[1],visual_y=vision[1],
            movement_y=flow[1],mid_offset_y=total[1],ik_position_mm=np.linalg.norm(tracking),
            moving_mm=np.linalg.norm(flow),angle_deg=expected['angle'])
        result.append(row)
    return result

def aggregate(data):
    metrics=['command_z','visual_z','movement_z','ik_position_mm','mid_depth_mm','pad_min_minus_mid_mm',
             'pad_min_mm','pad_max_mm','max_normal_mm','margin_mm','bound_depth_mm','mid_offset_y','visual_y',
             'movement_y','moving_mm','angle_deg']
    for g in GROUPS:
        for n in (1,2):
            part=[x for x in data if x['group']==g and x['grasp']==n]
            for k in metrics:
                samples=[x for x in part if x[k] is not None]
                a=np.array([x[k] for x in samples],dtype='d')
                assert np.isfinite(a).all()
                stats=[None]*6 if not len(a) else [np.min(a),np.median(a),np.quantile(a,.95),
                        np.max(a),np.median(abs(a)),np.quantile(abs(a),.95)]
                yield dict(group=g,grasp=n,metric=k,reached=len(part),n=len(a),n_absent=len(part)-len(a),
                    **dict(zip(('min','p50','p95','max','abs_p50','abs_p95'),stats)))

def run(root,episodes,closes,dest):
    hits=defaultdict(list)
    for c in closes:hits[c['key'],c['group']].append(c)
    data=[]
    for r in episodes:
        k,g=r['key'],r['group']
        if hits[k,g]:data.extend(analyse(root/k/g,r,hits[k,g]))
    assert len(data)==len(closes)
    files={'insertion':data,'insertion_groups':list(aggregate(data))}
    summary={}
    for k,v in files.items():
        f=dest/(k+'.csv')
        table(f,v)
        summary[f.name]=sha(f)
    dump(dest/'insertion.json',dict(source=sha(__file__),n=len(data),hashes=summary))
    print('Verified pad-depth identity',len(data),'recorded closures')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dev',action='store_true')
    args=p.parse_args()
    root=Z/('dev/gpilot' if args.dev else 'formal')
    s=root/'audit' if args.dev else Z/'summary'
    records=read(s/'episodes.json')
    assert len(records)==(4 if args.dev else 80)
    dest=s/'online'
    dest.mkdir(exist_ok=True,parents=True)
    run(root,records,read(s/'closes.json'),dest)
