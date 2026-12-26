"""NumPy-only action, closed-loop neural prior, and MPPI arithmetic checks."""
import numpy as np
from common7 import root,BASE,read,load,digest,sha,STAGES,LENGTHS,REMOVE,PROTECT,params,table,dump
from features7 import IDS,XYZ,Policy,observe,forward,TASK

equal,near = np.testing.assert_array_equal,np.testing.assert_allclose


def sparse(folder,record):
    ticks = record['tick']
    with np.load(folder/'frames.npz') as d:
        ids = (ticks-1440)//5
        equal(ticks,d['tick'][ids])
        return d['q'][ids][:,IDS]


def expected(phase,cursor,p,tip,gap,anchor):
    i = STAGES.index(phase)
    t = np.zeros(len(STAGES))
    t[i] = 1.
    u = cursor/LENGTHS[i]
    return np.r_[p.ravel(),tip[:3,3],tip[:3,:2].ravel(),gap,TASK,anchor,t,t*u,t*u*u,t*u*(1-u)].astype('f')


def student(case,points,model):
    policy = Policy(model)
    cond = read(case/'condition.json')
    assert cond['model_sha256']==policy.sha
    assert cond['group'] in 'BCDZ'
    d,a = load(case/'motion.npz'),load(case/'network.npz')
    executed = np.isfinite(a['issued']).all(1)
    n = len(executed)
    assert executed[:-1].all()
    t = a['tick']-1440
    idx = np.where(np.isin(d['phase'][5::5],STAGES))[0]*5
    equal(idx,t[executed])
    equal(a['phase'][executed],d['phase'][idx+5])
    equal(a['joint'],d['j'][t])
    near(a['posture'][executed],d['j'][idx+5,:4],atol=2e-10,rtol=0)
    near(a['rotation'][executed],d['goal'][idx+5,:3,:3],atol=2e-10,rtol=0)
    assert (d['count'][t]>0).all()
    near(a['issued'][executed],d['goal'][idx+5,:3,3]-d['tip'][idx,:3,3],atol=2.e-15,rtol=0)
    near(a['issued'][executed],d['tip'][idx+5,:3,3]-d['tip'][idx,:3,3],atol=1.e-7,rtol=0)
    if cond['group'] in 'BDZ':
        equal(a['issued'][executed],a['action'][executed])
    largest = 0.
    for i,j in enumerate(t):
        p = a['phase'][i]
        k = STAGES.index(p)
        cur = int(np.sum(a['phase'][:i]==p))
        assert a['cursor'][i]==cur
        assert a['frame'][i]==sum(LENGTHS[k//3*3:k])+cur
        if k%3==0 and cur==0:
            anchor = d['tip'][j,:3,3]
        equal(anchor,a['anchor'][i])
        x = expected(p,cur,points[i],d['tip'][j],d['gap'][j],anchor)
        equal(x,a['obs'][i])
        largest = max(largest,float(abs(policy(x)-a['action'][i]).max()))
    assert largest<1.e-6
    return a,dict(network=n,executed=len(idx),max_forward_m=largest,point_digest=digest(points))


def rollout_inputs(d,a,points,policy):
    n,h,_ = d['ref_x'].shape
    equal(d['tick'],a['tick'])
    equal(d['ref_x'][:,0],a['obs'])
    equal(d['ref_action'][:,0],a['action'])
    equal(d['phase_name'],a['phase'])
    equal(d['anchor'],a['anchor'])
    equal(d['start_j'],a['joint'])
    equal(d['issued'],a['issued'])
    equal(d['index'],a['frame'])
    active = d['ref_active']
    assert active[:,0].all() and not np.any(np.diff(active.astype(int),axis=1)>0)
    assert np.isnan(d['ref_x'][~active]).all() and not np.any(d['ref_action'][~active])
    n5 = int(active.all(1).sum())
    max_res,changed,moved = 0.,0,0
    for i,j in np.argwhere(active):
        half = 0 if a['phase'][i] in REMOVE else 3
        offset = d['index'][i]+j
        ends = np.cumsum(LENGTHS[half:half+3])
        k = int(np.searchsorted(ends,offset,side='right'))
        phase = STAGES[half+k]
        cursor = offset-(ends[k-1] if k else 0)
        if not j:
            x = a['obs'][i]
        else:
            tip,gap = d['tips'][i,8,j-1],d['gap'][i,8,j-1]
            x = expected(phase,cursor,points[i,j-1],tip,gap,d['anchor'][i])
            if np.any(x[:XYZ]!=d['ref_x'][i,j-1,:XYZ]):
                changed += 1
            if np.any(d['ref_action'][i,j]!=d['ref_action'][i,j-1]):
                moved += 1
        equal(x,d['ref_x'][i,j])
        max_res = max(max_res,float(abs(policy(x)-d['ref_action'][i,j]).max()))
    assert max_res<1.e-6
    return dict(decisions=n,full_five=n5,network_calls=int(active.sum()),
                future_inputs=int(active[:,1:].sum()),updated_shape=changed,
                different_actions=moved,max_forward_m=max_res)


def verify_mppi(d,info,trace,case):
    cfg = params()
    assert cfg==info['params'] and info['seed']==read(case/'condition.json')['scene']['seed']
    assert info['model']==read(case/'condition.json')['model_sha256']
    n,h,dim = d['ref_action'].shape
    assert h==5 and dim==3 and len(info['audit'])==n==info['decisions']
    assert info['order']==[7,2,5,0,3,6,1,4]
    assert d['error'].shape==(n,10)
    for i,r in enumerate(info['audit']):
        assert r['before']==r['after'] and d['tick'][i]==r['before']['tick']
        if d['ok'][i,8].all() and not info['zero']:
            assert r['swap'][0]==r['swap'][1] and len(r['swap'][0])==64
    rng = np.random.default_rng(info['seed'])
    eps = rng.normal(0,cfg['sigma_m'],(n,4,h,3))*int(not info['zero'])
    equal(d['noise'][:,:4],eps)
    equal(d['noise'][:,4:8],-eps)
    equal(d['noise'][:,8],0.)
    equal(d['noise'][:,9],d['weighted'])
    # All active candidates share a single unrolled prior, independently of lane.
    held = (d['phase']>0)&(d['phase']<=6)&d['ok']
    equal(d['applied'][held],d['noise'][held])
    open_hand = (d['phase']>6)&d['ok']
    equal(d['applied'][open_hand],0.)
    near(d['delta'][held],(d['ref_action'][:,None]+d['applied'])[held],atol=1.e-7,rtol=0.)
    position = d['tips'][...,:3,3]
    near(d['drift'][held],(position-d['ref_xyz'][:,None])[held],atol=1.e-12,rtol=0.)
    hit_open = (d['phase']>6)
    equal(d['unbind'][:, :, 0],False)
    equal(d['unbind'][:,:,1:],hit_open[:,:,1:]&~hit_open[:,:,:-1])
    endidx = np.where(np.isin(d['phase_name'],REMOVE),sum(LENGTHS[:3]),sum(LENGTHS[3:]))
    end = d['index'][:,None,None]+np.arange(h)+1==endidx[:,None,None]
    early = np.isin(d['phase'],[5,6])&(d['covered']/9400.>=.987)&(position[:,:,:,0]>.690)
    next_ok = d['ok'][:,:,1:]&held[:,:,:-1]
    equal(d['unbind'][:,:,1:][next_ok],(end|early)[:,:,:-1][next_ok])
    masks = load(case/'masks.npz')
    denom = np.array([np.sum(masks[k+'_covered'][0]) for k in PROTECT])
    equal(denom,info['denominators'])
    target = d['covered']/9400.
    cover = ~np.isin(d['phase_name'],REMOVE)
    target[cover] = 1.-target[cover]
    features = np.stack([target,(d['lost']/np.where(denom>0,denom,np.inf)).max(-1),
            (d['applied']**2).mean(-1)/cfg['scale_m']**2,
            (d['drift']**2).sum(-1)/cfg['drift_scale_m']**2,
            (np.maximum(0.,d['peak']-cfg['stretch_knee'])/cfg['stretch_scale'])**2],axis=-1)
    terms = features * [cfg['weight'][k] for k in ('target','exposure','action','drift','stretch')]
    terms *= (np.array(cfg['discount'])/sum(cfg['discount']))[:,None]
    terms[~d['ok']] = np.nan
    near(terms,d['terms'],atol=1.e-11,rtol=1.e-10)
    scores = terms.sum((2,3))
    scores[d['error']!=0] = np.nan
    near(scores,d['cost'],atol=1.e-11,rtol=1.e-10)
    assert (d['completed'][d['error']==0]==25).all()
    valid = np.isfinite(d['cost'][:,:8])
    for i in range(n):
        m = valid[i]
        w = np.zeros(8)
        z = d['cost'][i,:8][m]
        short = not d['ok'][i,8].all()
        reason = 'short_reference' if short else ('no_valid' if not len(z) else '')
        if len(z):
            a = np.exp((z.min()-z)/cfg['temperature'])
            w[m] = a/a.sum()
            if np.ptp(z)<=cfg['tie']:
                reason = 'no_contrast'
        near(w,d['weights'][i],atol=1.e-13,rtol=0.)
        mix = (w[:,None,None]*d['applied'][i,:8]).sum(0)
        near(mix,d['weighted'][i],atol=1.e-13,rtol=0.)
        def available(k):
            return bool(d['ok'][i,k,0] and d['failed_at'][i,k]!=1)
        if not reason and not available(9):
            reason = 'mix_'+info['errors'][d['error'][i,9]]
        assert d['reason'][i]==reason
        lane = 8 if reason else 9
        assert bool(d['fatal'][i])==bool(not available(lane))
        if d['fatal'][i]:
            assert np.isnan(d['issued'][i]).all()
            continue
        assert not (d['first_contact'][i,lane-8]>=0).any()
        expected_u = d['ref_action'][i,0] if reason else d['ref_action'][i,0]+mix[0]
        near(expected_u,d['issued'][i],atol=1.e-13,rtol=0.)
        end = d['tick'][i]+5-1440
        near(d['j'][i,lane,0],trace['j'][end],atol=2.e-10,rtol=0.)
        near(d['tips'][i,lane,0],trace['tip'][end],atol=2.e-10,rtol=0.)
    return n


def audit_policy(folder,model,dest=None):
    if not (folder/'network.npz').is_file():
        assert not read(folder/'timing.json')
        return dict(network=0)
    actual = sparse(folder,load(folder/'network.npz'))
    a,summary = student(folder,actual,model)
    piece = dict(points=actual)
    if (folder/'decisions.npz').is_file():
        info = read(folder/'planner.json')
        d = load(folder/'decisions.npz')
        q = np.load(folder/'predicted_q.npy',mmap_mode='r',allow_pickle=False)
        assert q.shape==(len(a['tick']),10,5,1891,3)
        piece['forecast'] = np.take(q[:,8],IDS,axis=2)
        summary.update(rollout_inputs(d,a,piece['forecast'],Policy(model)))
        verify_mppi(d,info,load(folder/'motion.npz'),folder)
        # A deterministic draw per sweep. Include all ten lanes and five poses.
        indices = []
        for lift in (True,False):
            full = np.flatnonzero((np.isin(a['phase'],REMOVE)==lift)&
                                  d['ref_active'].all(1)&(d['error']==0).all(1))
            if len(full):
                indices.append(int(full[len(full)//2]))
        piece['rows'] = np.array(indices,dtype=np.int32)
        piece['full'] = q[piece['rows']]
        summary['examples'] = indices
        del q
    if dest is not None:
        np.savez_compressed(dest/'observations.npz',**piece)
        dump(dest/'network_check.json',summary)
    return summary
