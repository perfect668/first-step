"""Acceptance at settled states. Independent measurements never modify the simulation."""
import json
from pathlib import Path
import sys
import numpy as np
from assess import save
from audit import inspect
from deformation import depth, stretch
from score import PROTECTED, measure, Rays
from simulation import stable, stability


def read(p):
    return json.loads(p.read_text())


def windows(out,d,c,states):
    """Compact sufficient statistics for M4 stability, plus raw windows on the server."""
    result = {}
    first = int(d['tick'][0])
    q,v = d['q'],d['v']
    ref = np.load(out/'settling0.npz')
    n = c['settling']['window']
    for key,row in states.items():
        j = row['tick']-first
        if j:
            a,b = q[j-n:j+1],v[j-n:j+1]
            assert not d['count'][j-n:j+1].any()
            assert n<=row['wait_ticks']<=c['settling']['timeout']
            assert (d['phase'][j-n+1:j+1]=='settle_'+key).all()
        else:
            a,b = ref['q'],ref['v']
            assert np.array_equal(a[-1],q[0]) and np.array_equal(b[-1],v[0])
        assert len(a)==n+1 and len(b)==n+1
        check = stability(a,b)
        assert check==row['window'] and stable(check,c)==row['stable']
        speed = np.linalg.norm(b,axis=-1)*1000
        result[key+'_v2'] = np.mean(speed**2,axis=1,dtype=np.float64)
        result[key+'_vmax'] = np.max(speed,axis=1)
        result[key+'_extent'] = np.linalg.norm(np.ptp(a,axis=0),axis=1)*1000
        result[key+'_tick'] = np.arange(row['tick']-n,row['tick']+1)
    np.savez_compressed(out/'windows.npz',**result)


def grips(d,events):
    tick = d['tick']
    count,ids,xyz = d['count'],d['ids'],d['held_xyz']
    tcp,gap,q = d['tip'],d['gap'],d['q']
    prev = np.full_like(ids,-1)
    closed = [r for r in events if r['event']=='close']
    released = [r for r in events if r['event']=='release']
    freed = [r for r in events if r['event']=='freed']
    assert len(released)==len(freed)<=len(closed)<=len(freed)+1
    for a,b,c in zip(closed,released,freed):
        assert a['ids']==b['ids']==c['ids'] and a['local_m']==b['local_m']
        assert events[0]['static_hash']==c['static_hash'] and b['tick']==c['tick']
        assert b['first_open_tick']==b['tick']+1
    for i,a in enumerate(closed):
        r = released[i] if i<len(released) else None
        start = a['tick']-tick[0]
        end = r['tick']-tick[0] if r else len(tick)-1
        mat = a['ids']
        assert np.allclose(gap[start:end+1],.004) and gap[start-1]>.004
        if r:
            assert gap[end+1]>.004
        if not mat:
            continue
        loc = np.array(a['local_m'])
        assert max(mat)<q.shape[1] and min(mat)>=0
        sample = np.array(a['samples_m'])
        assert np.all(np.abs(sample)<=[.009,.002,.012]) and (sample[:,2]<=0).all()
        if a['method']=='linear_edge':
            w = np.array(a['weights'])
            assert np.all((0<=w)&(w<=1)) and np.linalg.matrix_rank(w)==2
            np.testing.assert_allclose(w@loc,sample,atol=1.e-12)
        elif a['method']=='vertex':
            assert len(mat)==1
        else:
            raise ValueError(a)
        span = slice(start,end+1)
        prev[span,:len(mat)] = mat
        expected = loc@tcp[span,:3,:3].transpose(0,2,1)+tcp[span,None,:3,3]
        np.testing.assert_allclose(q[span][:,mat],expected,atol=2e-6,rtol=0)
        np.testing.assert_array_equal(xyz[span,:len(mat)],q[span][:,mat])
    assert np.array_equal(prev,ids) and np.array_equal(count,(ids>=0).sum(1))
    return closed,released


def probe(d,closes):
    z = d['q'][:,:,2]
    tick,phase = d['tick'],d['phase']
    t = closes[0]['tick']-tick[0]
    j = np.flatnonzero(phase=='hold')[-1]
    near = np.arange(0,z.shape[1],31)
    if closes[0]['ids']:
        nodes = np.array(closes[0]['ids'])
    else:
        k = np.argmin(np.linalg.norm(d['q'][t,near]-d['tip'][t,:3,3],axis=1))
        nodes = near[k:k+1]
    adj = [nodes[0]-31,nodes[-1]+31,*list(nodes+1)]
    p = np.r_[nodes,adj]
    return dict(start=int(tick[t]),hold=int(tick[j]),bound=closes[0]['ids'],
                observed=nodes,unbound_neighbors=adj,material_ids=p,
                lift_mm=(z[j,p]-z[t,p])*1000,drop_mm=(z[j,p]-z[-1,p])*1000,
                tool_lift_mm=(d['tip'][j,2,3]-d['tip'][t,2,3])*1000,
                max_absolute_edge_change_mm=np.abs(z[t:j+1,nodes]-z[t,nodes]).max()*1000)


def check(out,lib):
    mode = out.name
    d = np.load(out/'raw.npz')
    c,events,states = [read(out/name) for name in ('config.json','events.json','states.json')]
    assert len([e for e in events if e['event']=='reset'])==1 and events[0]['tick']==1440
    windows(out,d,c,states)
    closes,releases = grips(d,events)
    info = inspect(out,lib/'intersect.so')
    support = depth(out,lib/'depth.so')
    stretch(out)
    score = measure(out,Rays(lib/'vertical.so'))
    failure = [a['reason'] for a in events if a['event']=='stopped']
    if info['hits']:
        failure.append('robot surface intersection')
    if any(r['inside_frames'] for r in support.values()):
        failure.append('cloth mid-surface penetration')
    if not all(s['stable'] for s in states.values()):
        failure.append('settling timeout')
    if any(r['face']['covered'] for r in score.values()):
        failure.append('head/face covered')
    if score['S0']['right_calf']['fraction']<.90:
        failure.append('S0 coverage')
    if events[0]['shift_mm']==0:
        assert events[0]['reference_delta_mm']<.01
    if mode in ('miss','short'):
        stats = probe(d,closes)
        save(out/'probe.json',stats)
        assert len(closes)==len(releases)==1
        if mode=='miss':
            assert d['count'].max()==0 and stats['max_absolute_edge_change_mm']<5
        else:
            assert len(closes[0]['ids']) and 49<stats['lift_mm'][0]<51
            assert stats['drop_mm'][0]>30 and max(stats['lift_mm'][len(stats['bound']):])>5
    else:
        if len(closes)!=2 or not all(a['ids'] for a in closes) or len(releases)!=2:
            failure.append('two effective pinches and releases required')
        if 'S1' not in score or score['S1']['right_calf']['fraction']>.20:
            failure.append('S1 not reached or coverage high')
        if 'S2' not in score or score['S2']['right_calf']['fraction']<.90:
            failure.append('S2 not reached or coverage low')
        for stage in ('S1','S2'):
            if stage not in score:
                continue
            for k in PROTECTED:
                loss = score[stage][k]['exposed']
                if loss is not None and loss>.10:
                    failure.append(stage+' '+k+' exposure')
        if 'S2' in states:
            np.testing.assert_allclose(d['j'][-1],d['j'][0],atol=1.e-11)
            assert not d['count'][-1] and d['gap'][-1]==d['gap'][0]
    result = dict(name=mode,shift_mm=events[0]['shift_mm'],passed=not failure,reasons=failure,
                  closed=[e['ids'] for e in closes],released=len(releases),last=int(d['tick'][-1]))
    save(out/'result.json',result)
    print(result,flush=True)
    return result


if __name__=='__main__':
    for arg in sys.argv[2:]:
        result = check(Path(arg),Path(sys.argv[1]))
        if not result['passed'] and not result['shift_mm']:
            raise SystemExit('standard check failed')
