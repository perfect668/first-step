"""Wall-clock latencies from independent acquisition, observer and control traces."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from common9 import Z,read,rows,table,sha,dump
from evaluate93 import GROUPS,select
def quant(values):
    v=np.asarray(values,dtype='d')
    assert np.isfinite(v).all()
    p50,p95=np.quantile(v,[.5,.95])
    return dict(n=len(v),median=float(p50),p95=float(p95),max=float(v.max()),mean=float(v.mean()))

def profile(p,dev=False):
    g=p.name
    key=p.parent.name
    root=Z/'attempts'/key/g
    if dev:
        gpu=[p.parents[1].with_name(p.parents[1].name+g)/'gpu.json']
    else:
        gpu=sorted(root.glob('try_*/resources.json'))
    assert gpu
    records=[read(x) for x in gpu]
    c=read(p/'complete.json')
    cond=read(p/'condition.json')
    top=read(p/'observer.json')
    obs=select(top,'observation')
    acquisition=read(p/'acquire.json')
    logs=read(p/'timing.json')
    spans={t:v for t,_,v in acquisition['steps']}
    data=defaultdict(list)
    frame_logs=[];probe_logs=[]
    def add(unit,key,x):
        if x is not None:data[unit,key].append(float(x))
    for i,(im,e) in enumerate(zip(acquisition['render'],obs,strict=True)):
        assert im['tick']==e['tick']
        t=e['tick']
        a={k:im[k] for k in ('render_ms','pack_ms','audit_ms','archive_ms')}
        residual=e['frame_ms']-sum(a.values())
        assert residual>-.01
        a['transport_plus_rpc_ms']=max(residual,0)
        if i:a['warm_transport_plus_rpc_ms']=max(residual,0)
        a.update({k:e[k] for k in ('vision_ms','vision_rpc_ms','fusion_ms','geometry_ms','sensor_ms','frame_ms')})
        for k,x in a.items():add('exposure',k,x)
        fit=e['fit']
        frame_logs.append(dict(key=key,group=g,tick=t,pending=int(e['pending']),phase=e['context'],**a,
            head_colour=fit.get('n_colour',[0,0])[1],top_colour=fit.get('n_colour',[0,0])[0],
            head_planes=fit.get('n_plane',[0,0])[1],top_planes=fit.get('n_plane',[0,0])[0],
            conflicts=fit.get('n_conflict',0),fallback=int(fit.get('fallback',False)),
            residual_crossings=e['correction']['residual_crossings']))
    for row in logs:
        assert row['mppi_ms'] is None
        for k in ('ik_ms','network_ms','wall_to_action_ms','physics_rpc_ms','cycle_ms','until_reject_ms'):
            add('network_call',k,row.get(k))
    for evt in select(top,'verified_close'):
        start,end=evt['start'],evt['end']
        all_probe=[e for e in top if e.get('grasp')==evt['grasp'] and 'probe_ms' in e and start<=e['tick']<=end]
        frames=[e for e in obs if start<e['tick']<=end]
        assert len(all_probe)==evt['steps']+2 and len(frames)==evt['steps']
        verify=sum(e['probe_ms'] for e in all_probe)
        image=sum(e['sensor_ms'] for e in frames)
        physics=sum(v for t,v in spans.items() if start<=t<end)
        for e in all_probe:add(e['event'],'compute_ms',e['probe_ms'])
        for name,value in dict(verify_ms=verify,verify_and_sensors_ms=verify+image,
              physics_ms=physics,sensor_physics_and_verify_ms=verify+image+physics).items():add('probe',name,value)
        probe_logs.append(dict(key=key,group=g,grasp=evt['grasp'],start=start,end=end,sim_s=(end-start)/120,
             extra_commands_if_old_empty=evt['steps'] if not evt['original'] else 0,
             verification_ms=verify,sensor_ms=image,physics_ms=physics,decision=evt['label']))
    mem=max(x['peak_MiB'] for x in records)
    wall=dict(wall_s=c['wall_s'],execution_s=c['execution_s'],post_s=c['post_s'],reset_s=cond['reset_s'],
        sensor_sum_s=sum(e['sensor_ms'] for e in obs)*.001,sim_after_S0_s=(cond['physical_tick']-1440)/120,
        simulated_s=cond['physical_tick']/120,peak_MiB=mem)
    for k,v in wall.items():add('episode',k,v)
    row=dict(key=key,group=g,obs=len(obs),n_actions=len(logs),completed_network_cycles=sum(t.get('cycle_ms') is not None for t in logs),
        probes=len(probe_logs),gpu_samples=sum(x['n'] for x in records),initial_gpu_MiB=records[0]['start_MiB'],
        monitor_errors=sum(len(x['sensors_failed']) for x in records),**wall)
    return data,row,frame_logs,probe_logs

def run(dev=None):
    if dev:base,dest,keys=Z/'dev'/dev,Z/'dev'/dev/'audit',['tr00']
    else:base,dest,keys=Z/'formal',Z/'summary',[s['id'] for s in read(Z/'placements.json')['rows']]
    all_data=defaultdict(list)
    summary=[];frames=[];probes=[]
    for g in GROUPS:
        for key in keys:
            p=base/key/g
            a,r,f,h=profile(p,bool(dev))
            summary.append(r);frames.extend(f);probes.extend(h)
            for u,items in a.items():
                all_data[(g,*u)].extend(items)
                all_data[('all',*u)].extend(items)
    groups=[dict(group=g,unit=u,feature=k,**quant(v)) for (g,u,k),v in sorted(all_data.items())]
    table(dest/'timing.csv',groups)
    table(dest/'timing_episodes.csv',summary)
    table(dest/'timing_probes.csv',probes)
    table(dest/'timing_frames.csv',frames)
    print('profile',len(summary),len(frames),len(probes),'peak',max(x['peak_MiB'] for x in summary))
    return groups
if __name__=='__main__':
    import sys
    run(sys.argv[1] if len(sys.argv)>1 else None)
