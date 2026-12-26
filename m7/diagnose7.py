"""Post-training checks on the stored training and validation tables only.
No new rollouts, decisions, tuning or interpretation of synthetic inputs as trials.
"""
import argparse
from pathlib import Path
import numpy as np
from common7 import HERE,read,load,table,STAGES,REMOVE,RETURN,root
from features7 import Policy,XYZ


def stats(delta):
    a = np.linalg.norm(delta.astype(float),axis=-1)*1000.
    return dict(n=len(a),mean_mm=float(a.mean()),median_mm=float(np.median(a)),
                p95_mm=float(np.percentile(a,95)),max_mm=float(a.max()))


def groups(phase):
    yield 'all',np.ones(len(phase),bool)
    yield 'remove',np.isin(phase,REMOVE)
    yield 'cover',np.isin(phase,RETURN)
    for label in STAGES:
        sub = phase==label
        if sub.any():
            yield label,sub


def swapped(t):
    # Allow only other validation cases and match each of the 24 phase/progress fields.
    # All ordered pairs at each common cursor get the same weight.
    bins = {}
    for i,x in enumerate(t['x']):
        bins.setdefault(x[XYZ+16:].tobytes(),[]).append(i)
    src,dst = np.array([(a,b) for at in bins.values() for a in at for b in at if a!=b],int).T
    assert np.all(t['case'][src]!=t['case'][dst])
    np.testing.assert_array_equal(t['phase'][src],t['phase'][dst])
    np.testing.assert_array_equal(t['x'][src,XYZ+16:],t['x'][dst,XYZ+16:])
    z = t['x'][src].copy()
    z[:,:XYZ] = t['x'][dst,:XYZ]
    return src,dst,z


def measurements(evidence):
    dev = evidence/'development'
    models = evidence.parent/'models'
    valid = load(dev/'validation.npz')
    ids = set(read(evidence/'dataset.json')['validation'])
    assert set(valid['case'])==ids
    src,other,sw = swapped(valid)
    phase = valid['phase'][src]
    shape_move = np.linalg.norm((valid['x'][src,:XYZ]-sw[:,:XYZ]).reshape(len(sw),-1,3),axis=2).mean(1)
    rows,checks = [],[]
    datasets = {'teacher_train':load(dev/'train.npz'),
                'correction_train':load(dev/'round1/train.npz'),'teacher_validation':valid}
    for key in ('teacher_train','correction_train'):
        assert set(datasets[key]['case'])<=set(read(evidence/'dataset.json')['train'])
    for name,entry in read(models/'models.json').items():
        net = Policy(models/(name+'.npz'))
        assert net.sha==entry['sha256']
        for split,s in datasets.items():
            delta = net(s['x'])-s['y']
            for label,flag in groups(s['phase']):
                rows.append(dict(model=name,step=entry['step'],split=split,phase=label,**stats(delta[flag])))
        actual = net(valid['x'][src])
        changed = net(sw)-actual
        if net.blind:
            np.testing.assert_array_equal(changed,0.)
        for label,flag in groups(phase):
            checks.append(dict(model=name,step=entry['step'],phase=label,
                original_states=len(np.unique(src[flag])),other_states=len(np.unique(other[flag])),
                mean_material_change_mm=float(1000.*np.mean(shape_move[flag])),**stats(changed[flag])))
    return rows,checks


def build(evidence):
    rows,checks = measurements(evidence)
    table(evidence/'development/domain_errors.csv',rows)
    table(evidence/'development/cloth_sensitivity.csv',checks)
    print('DEVELOPMENT_INPUT_CHECK',len(rows),len(checks),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--evidence',type=Path)
    a = p.parse_args()
    build(a.evidence or root()/'bundle/m7/evidence')
