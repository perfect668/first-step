"""Trace edges at the actual close, and summarize heterogeneity across scenes.

No contact decision is derived from predicted geometry. An attempted edge can be
localized even on a miss, but contributes no "grasp neighborhood" in metrics8.
"""
import argparse
from input8 import project
from study8 import *
from grip_audit7 import intended

def closures(s):
    rig=read(A/'calibration.json')
    truth_to_sensor=np.linalg.inv(rig['T_bed_optical'])
    m7_index={}
    if s.pool=='comparison':
        m7_index={(r['case'],r['group']):r for r in rows(M/'evidence/capture.csv') if int(r['offset'])==0}
    trace=[]
    pairs=defaultdict(list)
    for r in s.rr:
        events=read(O/r['episode']/'events.json')
        close=[e for e in events if e['event']=='close']
        assert len(close)<=2
        for k in (1,2):
            rec=dict(**which(r),grasp=k,attempted=int(k<=len(close)),n=0,status='not_reached')
            if k>len(close):
                trace.append(rec)
                continue
            ev=close[k-1]
            t=ev['tick']
            j=(t-r['first'])//5
            T=np.array(ev['T'])
            assert s.data['tick'][r['start']+j]==t
            truth=s.q[s.ix(r)][j]
            pred=s.pred[s.ix(r)][j]
            item=intended(events,k,t,T,truth)
            ids=np.array(item['intended_ids'].split(),int)
            if s.pool=='comparison' and k==2:
                ref=m7_index[(r['scene'],r['group'])]
                assert t==int(ref['tick']) and ids[0]==int(ref['edge'])
                np.testing.assert_allclose(float(ref['margin_mm']),item['intended_margin_mm'],atol=.0001)
            edge=np.stack([truth[ids],pred[ids]]).astype('d')
            p=edge.mean(1)
            uv,z=project(p,rig['K'],truth_to_sensor)
            assert (z>0).all()
            delta=(p[1]-p[0])*1000.
            endpoints=np.linalg.norm(edge[0]-edge[1],axis=1)*1000.
            tool=delta@T[:3,:3]
            rec.update(n=1,status='bound' if ev['ids'] else 'miss',tick=t,intended=item['intended_ids'],
                bound=' '.join(map(str,ev['ids'])),spans=int(item['spans_both']),
                margin_mm=item.get('intended_margin_mm'),mean=float(np.linalg.norm(delta)),
                dx=delta[0],dy=delta[1],dz=delta[2],tool_axis_signed=tool[2],tool_axis_abs=abs(tool[2]),
                endpoint_mean=float(endpoints.mean()),endpoint_max=float(endpoints.max()),
                px_shift=float(np.linalg.norm(uv[1]-uv[0])),px_per_mm=float(rig['K'][0][0]*.001/z[0]))
            trace.append(rec)
            pairs['idx'].append(r['idx'])
            pairs['grasp'].append(k)
            pairs['tick'].append(t)
            pairs['ids'].append(ids)
            pairs['edge_m'].append(edge)
            pairs['T'].append(T)
            pairs['uv'].append(uv)
    if s.pool=='comparison':assert len(m7_index)==sum(x['attempted'] for x in trace if x['grasp']==2)
    table(s.p/'edge_attempts.csv',trace)
    sumrows=nested(trace,['grasp'],['mean','dx','dy','dz','tool_axis_abs','endpoint_mean','px_shift','px_per_mm'])
    for r in sumrows:
        a=[x for x in trace if x['grasp']==r['grasp'] and x['n'] and r['group'] in ('all',x['group'])]
        r.update(bound=sum(x['status']=='bound' for x in a),miss=sum(x['status']=='miss' for x in a),
            pooled_p95=stats([x['mean'] for x in a])['p95'],pooled_max=stats([x['mean'] for x in a])['max'])
    table(s.p/'edges.csv',sumrows)
    np.savez_compressed(s.p/'edge_witness.npz',**{k:np.asarray(v) for k,v in pairs.items()})
    print('EDGE_AUDIT_OK',s.pool,len(trace),len(pairs['idx']))

def scenes(s):
    modes=s.methods
    by=rows(s.p/'geometry_episodes.csv')
    angles=rows(s.p/'action_episodes.csv') if (s.p/'actions.npz').exists() else []
    allrows=[]
    for name in sorted({r['scene'] for r in s.rr}):
        for family,records,keys in [('geometry',by,('period','part')),('action',angles,('stage',))]:
            g=defaultdict(list)
            for r in records:
                if r['scene']==name:g[tuple(r[k] for k in keys)].append(r)
            for key,data in g.items():
                row=dict(scene=name,metric=family,**dict(zip(keys,key)))
                w=[r for r in data if int(r['n'])]
                count=[sum(int(r['n']) for r in w if r['method']==m) for m in modes]
                assert len(set(count))==1
                if not w:continue
                row.update(n=count[0],episodes=len({r['episode'] for r in w}))
                for m in modes:
                    row[m]=float(np.mean([float(r['mean']) for r in w if r['method']==m]))
                row['gain_mm']=row['mean']-row['rgb']
                row['gain_pct']=100*row['gain_mm']/row['mean'] if row['mean'] else None
                allrows.append(row)
    table(s.p/'scenes.csv',allrows)
    if not angles:return
    # Pooled quantiles supplement, but do not replace, the precommitted macro estimates.
    items=[]
    acts=load(s.p/'actions.npz')
    idx={r['idx']:r['group'] for r in s.rr}
    g=np.asarray([idx[k] for k in acts['episode']])
    for method in modes:
        for group in ['all','B','C']:
            for stage in (*STAGES,'uncover','cover','all'):
                k=np.isin(acts['phase'],STAGES if stage=='all' else REMOVE if stage=='uncover' else RETURN if stage=='cover' else [stage])
                if group!='all':k&=g==group
                y=acts['truth'][k]*1000.
                x=acts[method][k]*1000.
                valid=(np.linalg.norm(x,axis=1)>=.5)&(np.linalg.norm(y,axis=1)>=.5)
                opposite=int(np.count_nonzero(((x*y).sum(1)<0)&valid))
                err=np.linalg.norm(x-y,axis=1)
                rec=dict(group=group,stage=stage,method=method,**stats(err),
                    direction_valid=int(valid.sum()),opposite=opposite,above_1mm=int((err>1).sum()),
                    above_2mm=int((err>2).sum()),above_5mm=int((err>5).sum()))
                if len(err):
                    j=np.flatnonzero(k)[int(np.argmax(err))]
                    rec.update(episode=next(r['episode'] for r in s.rr if r['idx']==acts['episode'][j]),
                           tick=int(acts['tick'][j]),phase=acts['phase'][j])
                items.append(rec)
    table(s.p/'action_pooled.csv',items)
    print('SCENES_OK',s.pool,len(items),len(allrows),flush=True)

def regions(s):
    metrics=load(s.p/'by_material.npz')
    meta=load(A/'mesh.npz')
    f=metrics['values']
    archive=[]
    group_by=defaultdict(list)
    for i,m in enumerate(metrics['method']):
        group_by[(m,metrics['scene'][i])].append(f[i])
    for m in s.methods:
        avg=np.mean([np.mean(a,axis=0,dtype='d') for (model,_),a in group_by.items() if model==m],axis=0)
        assert avg.shape==(1891,)
        for j,d in enumerate(avg):
            a,b=divmod(j,31)
            archive.append(dict(method=m,id=j,row=a,col=b,from_head_mm=30*a,from_near_mm=30*b,
                mean_mm=float(d),near=int(j in meta['near']),foot=int(j in meta['foot']),
                policy=int(j in IDS)))
        if m=='rgb':print('MATERIAL_RANGE_MM',int(avg.argmin()),float(avg.min()),int(avg.argmax()),float(avg.max()))
    table(s.p/'materials.csv',archive)
    # A weighted space-time mean and quantiles, explicitly independent of
    # the official equal-scene, equal-episode geometry.csv.
    use=['all','near','foot','policy64','grasp1','grasp2','visible','occluded','self_hidden','robot_hidden']
    pooled=[]
    ids=np.arange(1891)
    for method in s.methods:
        dist=np.empty((s.n,1891),'f')
        masks={k:np.zeros_like(dist,dtype='?') for k in ['grasp1','grasp2','visible','occluded','self_hidden','robot_hidden']}
        for r in s.rr:
            sl=s.ix(r)
            y=next(v for k,v in s.estimates(r) if k==method)
            dist[sl]=np.linalg.norm(s.q[sl]-y,axis=2)*1000.
            tag=load(R/'visibility'/f"{r['idx']:03d}.npz")['tag'][:,0]
            masks['visible'][sl]=tag==0
            masks['occluded'][sl]=np.isin(tag,[1,2,3])
            masks['self_hidden'][sl]=tag==1
            masks['robot_hidden'][sl]=tag==2
            for j,a in enumerate(neighborhoods(r),1):masks[f'grasp{j}'][sl]=a['near']
        for k in use:
            if k in masks:sample=dist[masks[k]]
            elif k=='all':sample=dist
            else:sample=dist[:,IDS if k=='policy64' else meta[k]]
            pooled.append(dict(part=k,method=method,**stats(sample)))
        del dist,masks
    table(s.p/'geometry_pooled.csv',pooled)

def run(a):
    st=Study(a.pool,a.dir)
    closures(st)
    scenes(st)
    regions(st)
    print('DETAIL_OK',st.pool,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pool',choices=['validation','comparison','demo'])
    p.add_argument('--dir',type=Path)
    run(p.parse_args())
