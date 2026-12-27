"""Verify one M9.2 episode after closure of its archive. No simulator writes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from common9 import read,load,sha,digest,Z,N,PROTECT
from progress9 import basic
from queue9 import atomic
from measure9 import sensor,network,opening,_scalars
from pinlog9 import stats
from localfit9 import select,stitch
import policy

def measure(p,record,cohort,mode,destination,treatment_hash):
    receipt=read(p/'complete.json')
    for name,h in receipt['files'].items():
        assert sha(p/name)==h,(p,name)
    a=basic(p)
    assert a['key']==record['id']
    c=read(p/'condition.json')
    assert c['scene']==record and c['group']=='C' and c['started_empty'] and not c['disturb']
    assert not a['mppi'] and not a['pushed'] and (not a['network'] or a['est_first'])
    a.update(group='C',test=cohort,mode=mode,seed=record['seed'],source=p.relative_to(Z).as_posix(),
         receipt=sha(p/'complete.json'),initial=sha(p/'initial.json'),seal=treatment_hash,
         reused=int(cohort=='development' and mode=='stock'))
    if not a['reused']:assert receipt['seal']==treatment_hash
    v=load(p/'frames.npz');m=load(p/'estimate.npz')
    assert v['tick'][0]==1440 and v['count'][0]==0 and (v['ids'][0]==-1).all()
    ctrl=read(p/'observer.json');events=read(p/'events.json');timing=read(p/'timing.json')
    cov=load(p/'coverage.npz')
    acq,by=sensor(a,p,ctrl,m,v)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        acts=network(a,p,v,m,by,timing,cov,Path(tmp))
    assert all(not x['corrected'] for x in acts)
    a['network_held']=sum(int(x['held']) for x in acts)
    a['camera_start']=acq[0]['rgb'];a['mesh_start']=acq[0]['used_hash']
    assert len(a['camera_start'])==len(a['mesh_start'])==64
    window=opening(a,p,ctrl,v,by,cov,events)
    proof={}
    first=stats(p,False,mode=='fit',proof)
    again=stats(p,True)
    for k,sub in [('pinch',first),('regrip',again)]:
        if sub:
            for field,val in sub.items():
                if field not in ('scan_est','start_q','scan_rgb','close_rgb'):a[k+'_'+field]=val
    assert first['bound']==int(bool(a['first']))
    assert first.get('predicted')==a['est_first']
    assert (again['bound'] if again else 0)==int(bool(a['second']))
    # Independently reconstruct all measured targets from that tick's
    # conditioned mesh before inspecting any physical jaw outcome.
    from common9 import nominal
    spec,mesh=nominal()
    comparisons=[]
    if first['found']:
        i=first['edge']
        trace=[proof['scan'],*proof['tracking']]
        with select(mode=='fit'):
            for pos,z in enumerate(trace):
                j=by[z['tick']]
                q=m['used'][j]
                before=digest(q)
                chosen=next(r for r in policy.near_plan(q,mesh,spec['target'],True,i if pos else None) if r['i']==i)
                for k,w in z['measured'].items():np.testing.assert_array_equal(chosen[k],w)
                assert digest(q)==before
                idx=stitch(i)
                comparisons.append(dict(tick=z['tick'],i=int(i),points=q[idx] if idx is not None else None,
                          frame=z['measured'],q=before,truth=z['actual']))
    a['targets_checked']=len(comparisons)
    a['actual_stop']=' '.join(next((e['reason'] for e in ctrl if e['event']=='stopped'),'').split())
    a['first_hit']=min((e['start'] for e in read(p/'audit.json')['hits']),default=None)
    a['last_issued_tick']=max((e['tick'] for e in acts if e['issued']),default=None)
    a.update(estimated_held=int(bool(a['est_first'])),first_bound=int(bool(a['first'])),
             first_false_pos=int(not a['first'] and a['est_first']==1),
             first_false_neg=int(a['first']==1 and not a['est_first']))
    if a['passed']:assert a['first'] and a['second'] and a['releases']==2
    scan=[e for e in ctrl if e['event']=='rescan']
    witness=dict(scans=[dict(tick=e['tick'],selected=e['selected'] is not None) for e in scan],
                  held=[e for e in events if e['event'] in ('close','release','freed')],
                  est=[e for e in ctrl if e['event']=='estimated_close'],
                  states=read(p/'states.json'),scores=read(p/'scores.json'),
                  score=receipt['result'],init=read(p/'initial.json'),
                  triggered=window,targets=comparisons,geometry=proof,
                  network=[dict(tick=x['tick'],phase=x['phase'],issued=x['issued'],held=x['held']) for x in acts],
                  camera=[dict(tick=y['tick'],context=y['context'],rgb=y['rgb'],used=y['used_hash']) for y in acq])
    proof_files={k:dict(bytes=(p/k).stat().st_size,sha256=h) for k,h in
               {**receipt['files'],'complete.json':a['receipt']}.items()}
    atomic(destination,_scalars(dict(row=a,witness=witness,files=proof_files)))
    return a
