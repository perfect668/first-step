"""Whole-episode split enforcement, control times and supervision."""
from pathlib import Path
import numpy as np
from common7 import STAGES,REMOVE,LENGTHS,PROTECT,read,load,digest,sha,spec
from features7 import observe


def anchors(d):
    pos = d['tip'][:,:3,3]
    starts = [pos[i] for i,p in enumerate(d['phase']) if p in ('to_knee','spread') and d['cursor'][i]==0]
    return np.stack([starts[int(p not in REMOVE)] for p in d['phase']])


def extract(folder,purpose):
    cond = read(folder/'condition.json')
    meta = cond['scene']
    assert meta==spec(meta['id'])
    if purpose=='train':
        assert meta['split'] in ('train','train_reserve') and cond['group'] in ('A','D')
    else:
        assert purpose=='validation' and meta['split']=='validation' and cond['group']=='A'
    info = dict(id=meta['id'],source=cond['group'],path=folder.as_posix(),n=0,
                s0=read(folder/'initial.json')['q'])
    if not (folder/'steps.npz').is_file():
        return info,None
    d = load(folder/'steps.npz')
    with np.load(folder/'frames.npz') as f:
        ix = d['frame']
        np.testing.assert_array_equal(d['tick'],f['tick'][ix])
        np.testing.assert_array_equal(d['end'],f['tick'][ix+1])
        np.testing.assert_array_equal(d['end']-d['tick'],5)
        np.testing.assert_array_equal(d['phase'],f['phase'][ix+1])
        for k in ['j','gap','tip','ids']:
            np.testing.assert_array_equal(d[k],f[k][ix])
        np.testing.assert_array_equal(f['goal'][ix+1],d['command'])
        np.testing.assert_array_equal(f['tip'][ix+1],d['reached'])
        np.testing.assert_array_equal(d['actual'],d['reached'][:,:3,3]-d['tip'][:,:3,3])
        np.testing.assert_array_equal(d['delta'],d['command'][:,:3,3]-d['tip'][:,:3,3])
        assert np.max(abs(d['actual']-d['delta']))<1.e-7
        q = f['q'][ix]
    x = np.stack([observe(*r) for r in zip(q,d['tip'],d['gap'],d['phase'],d['cursor'],anchors(d),strict=True)])
    info.update(frames_sha256=sha(folder/'frames.npz'),steps_sha256=sha(folder/'steps.npz'))
    if cond['group']=='D':
        v = load(folder/'labels.npz')
        n = len(x)
        np.testing.assert_array_equal(v['tick'][:n],d['tick'])
        np.testing.assert_array_equal(v['obs'][:n],x)
        y = v['label'][:n]
        keep = v['valid'][:n]
        np.testing.assert_allclose(v['student'][:n],d['actual'],atol=1.e-7,rtol=0)
        info['labels_sha256'] = sha(folder/'labels.npz')
    else:
        y = d['delta']
        keep = np.ones(len(y),bool)
        if purpose=='train':
            # Only supervise segments demonstrated to be valid, including a
            # completed lift before a failed second grasp. No partial IK labels.
            result = read(folder/'result.json')
            states,scores = read(folder/'states.json'),read(folder/'scores.json')
            hits = np.load(folder/'intersections.npz')
            collisions = hits['tick'][(hits['first_face']>=0).any(1)]
            inside = any(v['inside_frames'] for v in read(folder/'support.json').values())
            def good(name):
                if name not in states or not states[name]['stable'] or inside:
                    return False
                if len(collisions) and collisions.min()<=states[name]['tick']:
                    return False
                b = scores[name]
                val = b['right_calf']['fraction']
                return (val<=.20 if name=='S1' else val>=.90) and not b['face']['covered'] and all(
                    (b[k]['exposed'] or 0)<=.10 for k in PROTECT)
            keep = np.where(np.isin(d['phase'],REMOVE),good('S1'),good('S2'))
    info['n'] = int(keep.sum())
    assert np.isfinite(y[keep]).all() and np.isfinite(x).all()
    if not keep.any():
        return info,None
    return info,dict(x=x[keep],y=y[keep].astype('f'),tick=d['tick'][keep],phase=d['phase'][keep],
         source=np.array([cond['group']]*info['n']),case=np.array([meta['id']]*info['n']))


def combine(folders,purpose):
    result,items = [],[]
    for folder in folders:
        rec,data = extract(folder,purpose)
        result.append(rec)
        if data is not None:
            items.append(data)
    assert len(items)>0
    return result,{k:np.concatenate([a[k] for a in items]) for k in items[0]}
