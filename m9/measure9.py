"""Immutable execution in, event tables and scoring witnesses out. No control path."""
from pathlib import Path
import os,sys,shutil
from time import time
import numpy as np
from common9 import *
from progress9 import basic,pairing
from grip9 import assess
from freeze9 import prefix
from features7 import observe,IDS,Policy
from cost6 import combine
from common7 import params
from queue9 import atomic,lock
from functools import lru_cache

def _scalars(x):
    if isinstance(x,dict):return {k:_scalars(v) for k,v in x.items()}
    if isinstance(x,list):return [_scalars(v) for v in x]
    if isinstance(x,np.ndarray):return _scalars(x.tolist())
    if isinstance(x,np.generic):return _scalars(x.item())
    if type(x)==float and not np.isfinite(x):return None
    return x

def first(l):return next(iter(l),None)
def mm(x):return np.linalg.norm(x,axis=-1)*1000.
def events(records,key):return [r for r in records if r['event']==key]

@lru_cache(1)
def policy():return Policy(POLICY)

def opening(a,p,obs,view,log,cov,gtlog):
    checks={}
    for e in events(obs,'spread_check'):
        t=e['tick']
        assert t not in checks or checks[t]==e['fraction']
        checks[t]=e['fraction']
    series=[]
    assert cov['total']==9400
    for tick,f in sorted(checks.items()):
        i=(tick-1440)//5
        x=float(view['tip'][i,0,3])
        truth=cov['count'][tick-1440]/9400
        if a['group'] in 'AB':assert truth==f
        assert tick in log
        series.append(dict(tick=tick,tip_x=x,estimate_pct=f*100,truth_pct=truth*100,
            position=int(x>.690),trigger=int(x>.690 and f>=.987),truth_trigger=int(x>.690 and truth>=.987)))
    for label in ('trigger','truth_trigger'):
        a[label+'_tick']=first(e['tick'] for e in series if e[label])
    a['distinct_checks']=len(series)
    a['duplicates']=len(events(obs,'spread_check'))-len(series)
    a['x_reached']=int(any(e['position'] for e in series)) if series else None
    rt=events(gtlog,'release')
    a['release_tick']=rt[1]['tick'] if len(rt)>1 else None
    a['release_mode']=None
    if len(rt)>1:
        assert series and rt[1]['tick']==(a['trigger_tick'] or series[-1]['tick'])
        a['release_mode']='threshold' if a['trigger_tick'] else 'phase_end'
    if a['trigger_tick'] and a['truth_trigger_tick']:
        a['crossing_delta_ticks']=a['trigger_tick']-a['truth_trigger_tick']
    return series

def sensor(a,p,ctrl,obs,v):
    renders=read(p/'acquire.json')
    online={u['tick']:u for u in renders['render']}
    series=[]
    by={}
    for i,e in enumerate(events(ctrl,'observation')):
        t=e['tick']
        assert t==obs['tick'][i]==renders['observed'][i] and t not in by and (t-1440)%5==0
        row=(t-1440)//5
        q=v['q'][row]
        raw,used=obs['raw'][i],obs['used'][i]
        assert digest(raw)==e['raw_hash'] and digest(used)==e['used_hash']
        assert e['rgb']==obs['rgb'][i] and e['crop']==obs['crop'][i]
        assert t==v['tick'][row] and np.array_equal(obs['j'][i],v['j'][row])
        if a['group'] in 'CD':
            assert online[t]['rgb']==e['rgb'] and len(e['crop'])==64
        else:
            np.testing.assert_array_equal(q,used)
            assert not e['rgb'] and not online
        pin=e['grip']['ids']
        raw_mm=mm(raw-q)
        used_mm=mm(used-q)
        r=dict(tick=t,context=e['context'],rgb=e['rgb'],crop=e['crop'],
             render_ms=online[t]['render_ms'] if online else None,frame_rpc_ms=e['frame_ms'],
             vision_ms=e['vision_ms'] if online else None,vision_rpc_ms=e['vision_rpc_ms'] if online else None,
             geometry_ms=e['geometry_ms'] if online else None,sensor_ms=e['sensor_ms'],
             raw_mm=raw_mm.mean(),used_mm=used_mm.mean(),raw64_mm=raw_mm[IDS].mean(),used64_mm=used_mm[IDS].mean(),
             used_p95_mm=np.percentile(used_mm,95),correction_mm=mm(used-raw).mean(),
             max_correction_mm=mm(used-raw).max(),self_crossings=e['correction'].get('residual_crossings'),
             true_pins=v['count'][row],estimated_prior_pins=len(pin),used_hash=e['used_hash'])
        series.append(r)
        by[t]=i
    assert len(series)==len(obs['tick'])==len(renders['observed']) and (not online or len(online)==len(by))
    a['observations']=len(series)
    return series,by

def network(a,p,v,obs,by,times,cov,dst):
    if not times:
        a.update(issued=0,corrected=0,fallback=0,fatal=0,solver_fails=0,mppi_usable=0)
        return []
    net=load(p/'network.npz')
    use=a['group'] in 'BD'
    evidence={k:net[k] for k in ['tick','obs','phase','cursor','anchor','action','issued']}
    assert len(net['tick'])==len(times)
    options=params()
    if use:
        m=load(p/'decisions.npz')
        planner=read(p/'planner.json')
        assert planner['initial']==digest(obs['used'][0]) and planner['params']==options
        assert planner['decisions']==len(times)==len(m['tick'])
        assert planner['model']==policy().sha
        rng=np.random.default_rng(read(p/'condition.json')['scene']['seed'])
        assert all(u['input']==m['input_hash'][0] for u in planner['warmup'])
        a.update(warm_ms=planner['warmup_ms'],planner_init_ms=planner['setup_ms'])
        for k in ('weights','weighted','cost','reason','fatal','error','failed_at','solver_error',
                  'noise','applied','ref_active','ref_action','input_hash','covered','ok','completed'):
            evidence['plan_'+k]=m[k]
    rows=[]
    for i,timing in enumerate(times):
        t=timing['tick']
        phase=timing['phase']
        j=(t-1440)//5
        assert v['tick'][j]==t==net['tick'][i] and phase==net['phase'][i]
        q=obs['used'][by[t]]
        u=net['action'][i]
        x=observe(q,v['tip'][j],v['gap'][j],phase,timing['cursor'],net['anchor'][i])
        np.testing.assert_array_equal(net['obs'][i],x)
        np.testing.assert_allclose(u,policy()(x),rtol=0,atol=1.e-10)
        assert net['observation'][i]==digest(q)
        delta=net['issued'][i]
        issued=bool(np.isfinite(delta).all())
        if issued:
            assert v['tick'][j+1]==t+5 and v['phase'][j+1]==phase
            actual=v['tip'][j+1,:3,3]-v['tip'][j,:3,3]
            assert mm(actual-delta)<1e-4
        else:
            assert j==len(v['tick'])-1 and i==len(times)-1
            actual=np.full(3,np.nan)
        item=dict(**timing,issued=int(issued),held=int(v['count'][j]>0),corrected=0,
           correction_mm=mm(delta-u),fallback=0,fatal=0,solver_fails=0,mppi_usable=0)
        if 'error' in item:item['error']=' '.join(str(item['error']).split())
        for label,val in [('prior',u),('issue',delta),('actual',actual)]:
            for axis,n in zip('xyz',val):item[label+'_'+axis+'_mm']=1000*n
        if use:
            assert m['tick'][i]==t
            z=rng.normal(0,options['sigma_m'],(4,5,3))
            np.testing.assert_array_equal(m['noise'][i,:8],np.concatenate([z,-z]))
            w,mix,why=combine(m['cost'][i,:8],m['applied'][i,:8],options)
            reason=str(m['reason'][i])
            np.testing.assert_allclose(w,m['weights'][i],rtol=0,atol=1.e-12)
            np.testing.assert_allclose(mix,m['weighted'][i],rtol=0,atol=1.e-12)
            np.testing.assert_array_equal(m['ref_x'][i,0],x)
            np.testing.assert_array_equal(m['ref_action'][i,0],u)
            if reason not in ('short_reference',) and not reason.startswith('mix_'):assert why==reason
            failed=bool(m['fatal'][i])
            assert (not failed) or (not issued)
            if issued:
                np.testing.assert_array_equal(m['issued'][i],delta)
                np.testing.assert_array_equal(delta,u if reason else u+mix[0])
            usable=reason!='short_reference'
            item.update(fallback=int(bool(reason) and issued),reason=reason,fatal=int(failed),
               corrected=int(issued and not reason and mm(delta-u)>1e-9),
               valid=int((m['error'][i,:8]==0).sum()),solver_fails=int((m['solver_error'][i]!=0).sum()),
               ref_error=planner['errors'][m['error'][i,8]],trial_error=planner['errors'][m['error'][i,9]],
               mppi_usable=int(usable),ref_cost=m['cost'][i,8],mix_cost=m['cost'][i,9],
               prior_calls=m['ref_active'][i].sum(),snapshot=m['input_hash'][i])
            if issued:
                q1=v['q'][j+1]
                err=mm(q1-m['q_first'][i])
                which=8 if reason else 9
                pred=m['covered'][i,which,0]
                assert m['ok'][i,which,0] and np.isfinite(err).all()
                item.update(next_mm=err.mean(),next_p95_mm=np.percentile(err,95),next64_mm=err[IDS].mean(),
                     predicted_pct=pred/94.,next_pct=cov['count'][t+5-1440]/94.,
                     frame_mm=mm(q-v['q'][j]).mean())
        elif issued:np.testing.assert_array_equal(u,delta)
        rows.append(item)
    for k in ('issued','corrected','fallback','fatal','solver_fails','mppi_usable'):
        a[k]=int(sum(x[k] for x in rows))
    np.savez_compressed(dst/'inputs.npz',**evidence)
    return rows

def pack_states(p,dst):
    scores=read(p/'scores.json')
    masks=load(p/'masks.npz')
    pack=dict(tick=masks['tick'],names=masks['names'])
    for zone in scores['S0']:
        x=masks[zone+'_covered']
        pack[zone]=np.packbits(x,axis=1)
        pack[zone+'_n']=x.shape[1]
    for k,v in load(p/'windows.npz').items():
        # Arrays required to recompute the full M4 settling verdict.
        pack['window_'+k]=v
    np.savez_compressed(dst/'states.npz',**pack)

def analyze(p,dst):
    dst.mkdir(parents=True,exist_ok=True)
    c=read(p/'complete.json')
    for k,h in c['files'].items():assert sha(p/k)==h,(p,k)
    data=basic(p)
    view=load(p/'frames.npz')
    obs=load(p/'estimate.npz')
    ctrl=read(p/'observer.json')
    times=read(p/'timing.json')
    gt=read(p/'events.json')
    cov=load(p/'coverage.npz')
    prefix_info=prefix(p)
    data.update(through_first=prefix_info['hash'],through_tick=prefix_info['last'],
                initial=sha(p/'initial.json'),receipt=sha(p/'complete.json'))
    shots,by=sensor(data,p,ctrl,obs,view)
    spread=opening(data,p,ctrl,view,by,cov,gt)
    actions=network(data,p,view,obs,by,times,cov,dst)
    grips=assess(p,view,obs)
    assert data['network']==len(actions) and data['observations']==len(shots)
    # All M5 scores, no rubric based on estimates.
    pack_states(p,dst)
    audit=read(p/'audit.json')
    data['speed_ratio']=audit['ratio_max']
    data['swept_hits']=sum(v['ticks'] for v in audit['hits'])
    data['first_hit']=min((v['start'] for v in audit['hits']),default=None)
    data['intersect_links']='|'.join('+'.join(v['links']) for v in audit['hits'])
    data['max_pin_error_m']=audit['tracked_pin_error_m']
    data['peak_strain']=max((r['peak_ratio'] for r in read(p/'strain.json')),default=None)
    report=dict(episode=data,sensors=shots,spread=spread,actions=actions,grips=grips,
        initial=read(p/'initial.json'),states=read(p/'states.json'),hits=audit['hits'],
        closes=events(gt,'close'),estimated_closes=events(ctrl,'estimated_close'),
        releases=events(gt,'release'),support=read(p/'support.json'),push=read(p/'push.json'),
        stages=events(gt,'stage'),motion_sha=c['files']['motion.npz'],
        controls_sha=c['files'].get('commands.npz'),raw_sha=read(p/'q120.json')['raw_sha256'])
    atomic(dst/'report.json',_scalars(report))
    print('MEASURED',p.relative_to(Z),len(grips),len(actions),len(spread),flush=True)

if __name__=='__main__':
    for name in sys.argv[1:]:
        p=Z/name
        analyze(p,Z/'measures'/name)
