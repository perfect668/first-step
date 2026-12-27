"""Offline counterfactual. Swap only the first 192 entries of frozen M7 input."""
import argparse
from study8 import *
from features7 import Policy,observe,XYZ

def replay(r,st,net):
    p=O/r['episode']
    if not (p/'network.npz').exists():return None
    w=load(p/'network.npz')
    data=st.data
    ticks=data['tick'][indices(r)]
    local=np.searchsorted(ticks,w['tick'])
    np.testing.assert_array_equal(ticks[local],w['tick'])
    ix=r['start']+local
    y,obs=[],[]
    cursor=defaultdict(int)
    anchors={}
    for k,(i,phase) in enumerate(zip(ix,w['phase'])):
        segment=0 if phase in REMOVE else 1
        if phase in ('to_knee','spread') and cursor[phase]==0:
            anchors[segment]=data['tip'][i,:3,3]
        anchor=anchors[segment]
        assert cursor[phase]==w['cursor'][k] and phase in STAGES
        np.testing.assert_allclose(anchor,w['anchor'][k],atol=2.e-10,rtol=0)
        a=observe(st.q[i-st.offset],data['tip'][i],data['gap'][i],phase,cursor[phase],anchor)
        cursor[phase]+=1
        obs.append(a)
        y.append(net(a))
    obs=np.stack(obs)
    y=np.stack(y)
    np.testing.assert_array_equal(obs,w['obs'])
    delta=np.linalg.norm(y-w['action'],axis=1)
    assert np.max(delta)<1e-8
    if r['group']=='B':
        valid=np.isfinite(w['issued']).all(1)
        np.testing.assert_allclose(w['action'][valid],w['issued'][valid],rtol=0,atol=1.e-10)
    return dict(row=ix,tick=w['tick'],obs=obs,phase=w['phase'],truth=y,logged=w['action'],issued=w['issued'])

def run(pool,output=None,check=False):
    st=Study(pool,output,not check)
    net=Policy(POLICY)
    assert net.sha==POLICY_SHA and not net.blind
    attempts=[]
    audit=[]
    detailed=defaultdict(list)
    raw=[]
    summaries=[]
    groups=(*STAGES,'uncover','cover','all')
    for r in st.rr:
        if not (r['group'] in ('B','C') and (pool=='comparison' or
                r['episode'].startswith(('pretest/online/','validation/online6500/')))):continue
        attempts.append(r)
        a=replay(r,st,net)
        entry=dict(**which(r),n=0,max_replay_mm=None)
        if a:
            n=len(a['row'])
            matched=np.linalg.norm(a['truth']-a['logged'],axis=1)*1000
            issued=np.linalg.norm(a['issued']-a['logged'],axis=1)*1000
            entry.update(n=n,max_replay_mm=matched.max(),issued_valid=int(np.isfinite(issued).sum()),
                issued_diff_mm=float(np.nanmean(issued)),issued_changed=int((issued>1.e-9).sum()))
        audit.append(entry)
        if check:continue
        if a:
            for key,v in a.items():detailed[key].append(v)
            detailed['episode'].append(np.full(len(a['row']),r['idx']))
            idx=a['row']-r['start']
            ref=a['obs']
        for method,xyz in st.estimates(r):
            if method=='truth':continue
            if a:
                x=ref.copy()
                x[:,:XYZ]=xyz[idx][:,IDS,:].reshape(len(x),-1)
                np.testing.assert_array_equal(x[:,XYZ:],ref[:,XYZ:])
                y=np.stack([net(o) for o in x])
                detailed[method].append(y)
                detailed[method+'_64'].append(x[:,:XYZ].reshape(-1,64,3))
                diff=(y-a['truth'])*1000
                err=np.linalg.norm(diff,axis=1)
                true_norm=np.linalg.norm(a['truth'],axis=1)*1000
                pred_norm=np.linalg.norm(y,axis=1)*1000
                angle=np.degrees(np.arccos(np.clip((y*a['truth']).sum(1)*1e6/
                                    np.maximum(1e-12,true_norm*pred_norm),-1.,1.)))
                mask=(true_norm>=.5)&(pred_norm>=.5)
                for k,t in enumerate(a['tick']):
                    row=dict(**fingerprint(r,method),tick=t,phase=a['phase'][k],
                        error_mm=err[k],angle_deg=angle[k] if mask[k] else None)
                    for j,axis in enumerate('xyz'):
                        row.update({f'{p}_{axis}_mm':v for p,v in (
                           ('true',a['truth'][k,j]*1000),('pred',y[k,j]*1000),('diff',diff[k,j]))})
                    raw.append(row)
            for stage in groups:
                if a:
                    labels=STAGES if stage=='all' else REMOVE if stage=='uncover' else RETURN if stage=='cover' else [stage]
                    k=np.isin(a['phase'],labels)
                else:k=np.zeros(0,dtype=bool)
                row=dict(**fingerprint(r,method),stage=stage,**stats(err[k] if k.any() else []))
                if k.any():
                    row.update(frames=int(k.sum()),max_tick=int(a['tick'][np.flatnonzero(k)[np.argmax(err[k])]]),
                        gt_length=true_norm[k].mean(),vis_length=pred_norm[k].mean(),angles=int((mask&k).sum()),
                        angle=float(np.mean(angle[k&mask])) if (k&mask).any() else None)
                    for j,axis in enumerate('xyz'):
                        row['delta_'+axis]=float(diff[k,j].mean())
                        row['true_'+axis]=float(a['truth'][k,j].mean()*1000)
                        row['pred_'+axis]=float(y[k,j].mean()*1000)
                else:row.update(frames=0,angles=0)
                summaries.append(row)
    if pool=='comparison':
        assert len(attempts)==12
        for group,expected in [('B',967),('C',933)]:
            assert sum(r['n'] for r in audit if r['group']==group)==expected
    assert attempts
    table(st.p/'replay.csv',audit)
    print('REPLAY_OK',pool,len(attempts),sum(x['n'] for x in audit),
          max(x['max_replay_mm'] or 0 for x in audit),flush=True)
    if check:return
    table(st.p/'action_steps.csv',raw)
    table(st.p/'action_episodes.csv',summaries)
    names=['mean','median','p95','angle','gt_length','vis_length']+[p+'_'+x for p in ('delta','true','pred') for x in 'xyz']
    result=nested(summaries,('method','stage'),names,('n','angles'))
    table(st.p/'actions.csv',result)
    np.savez_compressed(st.p/'actions.npz',**{k:np.concatenate(v) for k,v in detailed.items()})
    for x in result:
        if x['method']=='rgb' and x['stage'] in ('all','uncover','cover','to_foot','drape'):
            print(x['group'],x['stage'],x['n'],x['mean'],x['p95'],x.get('max'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pool',choices=['validation','comparison'])
    p.add_argument('--dir',type=Path)
    p.add_argument('--check',action='store_true')
    o=p.parse_args()
    run(o.pool,o.dir,o.check)
