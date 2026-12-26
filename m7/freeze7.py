"""Closed-loop no-noise reproduction and a code + data lock before comparison."""
from pathlib import Path
import sys
import numpy as np
from common7 import read,dump,load,sha,HERE,BASE,PARENT,root,scenes,teacher,spec,params,digest
from series7 import execute
from measure7 import outcomes
from trace7 import audit_policy
from lock7 import verify,now

CORE = ('base7.json split.json split7.py protocol7.json common7.py lock7.py scene7.py record7.py '
        'features7.py data7.py train7.py expert7.py kin7.py student7.py refine7.py run7.py '
        'series7.py tune7.py select7.py config/regularized.json freeze7.py measure7.py trace7.py prepare7.sh env7.sh clock7.py').split()


def current():
    return {n:sha(HERE/n) for n in CORE}


def chosen(o,name):
    return read(o/'training'/name/'choice.json')['best']


def pretest(o,name,case=None):
    verify(o)
    entry = chosen(o,name)
    p = o/'training'/name
    meta = read(p/'training.json')
    assert not meta['settings']['blind'] and meta['settings']['dagger']
    validation = o/'validation'/entry['key']
    if case is None:
        # Select a development trajectory spanning both sweeps for the software check.
        # Public comparison IDs cannot be requested here.
        trials = [outcomes(validation/k) for k in read(o/'dataset.json')['validation']]
        possible = [r for r in trials if r['passed']]
        case = max(possible,key=lambda r:r['decisions'])['case'] if possible else 'tr00'
    assert spec(case)['split'] in ('train','train_reserve','validation')
    model = o/entry['weight']
    assert sha(model)==entry['sha256']
    check = o/'pretest'/name/case
    out = {}
    for arm in 'BZC':
        folder = check/arm
        run = execute(case,arm,folder,model,True)
        assert run['initial']==read(teacher(case)/'initial.json')
        proof = audit_policy(folder,model,folder)
        out[arm] = dict(check=proof,passed=run['result']['passed'],hash=sha(folder/'raw.npz'))
        if arm=='B':
            assert proof['network']>=129
            if (validation/case).is_dir():
                assert read(validation/case/'record.json')['source']==out[arm]['hash']
        elif arm=='Z':
            assert proof['network']==out['B']['check']['network']
            assert proof['full_five']>0 and proof['future_inputs']==proof['updated_shape']
            assert proof['different_actions']>0
            # Equality of archives and of the actual arrays, not just final scores.
            for filename in ('raw.npz','frames.npz','motion.npz','network.npz','steps.npz',
                             'events.json','windows.npz','coverage.npz','states.json',
                             'scores.json','masks.npz','intersections.npz','settling0.npz'):
                assert sha(check/'B'/filename)==sha(folder/filename),filename
            with np.load(check/'B/raw.npz') as b,np.load(folder/'raw.npz') as z:
                for k in b.files:
                    np.testing.assert_array_equal(b[k],z[k])
            d = load(folder/'decisions.npz')
            assert not d['noise'].any() and not d['fatal'].any()
            np.testing.assert_array_equal(d['issued'],d['ref_action'][:,0])
            print('ZERO_IDENTICAL',out['B']['hash'],proof,flush=True)
        else:
            assert proof['full_five'] and proof['examples']
            print('NONZERO_PERMUTED',proof,flush=True)
    summary = dict(utc=now(),key=case,model=entry,comparisons=out,code=current(),
                   passed_zero=True,order=read(HERE/'protocol7.json')['noise_order'])
    dump(check/'verification.json',summary)
    print('PREFLIGHT_OK',case,flush=True)


def freeze(o,net,blind,zero_case=None):
    verify(o)
    target = o/'freeze.json'
    assert not target.exists() and not (o/'formal').exists()
    em = chosen(o,net)
    match = read(o/'training'/blind/'choice.json')
    assert match['blind_match']==net and match['best']['step']==em['step']
    assert read(o/'training'/net/'choice.json')['rounds']
    if zero_case:
        src = o/'pretest'/net/zero_case/'verification.json'
    else:
        src, = list((o/'pretest'/net).glob('*/verification.json'))
    pre = read(src)
    assert pre['model']==em and pre['passed_zero'] and pre['code']==current()
    assert sha(o/em['weight'])==em['sha256']
    assert read(o/'teacher_probe.json')['max_m']<2.e-8
    keys = [r['id'] for r in scenes() if r['split']=='comparison']
    assert len(keys)==6
    assert sum(r['split']=='reserve_M9' for r in scenes())==20
    previous = {k:read(teacher(k)/'initial.json')['q'] for part in ('train','validation')
                for k in read(o/'dataset.json')[part]}
    assert len(set(previous.values()))==len(previous) and not set(previous)&set(keys)
    paths = ['dataset.json','start.json','teacher_probe.json',str(src.relative_to(o))]
    decision = read(o/'selection.json')
    assert decision['selected']==net and decision['options'][net]==em
    paths.append('selection.json')
    for n in ('bc',*decision['options'],blind):
        paths.extend('training/'+n+'/'+f for f in ['training.json','choice.json','metrics.csv','order.npz'])
        for v in read(o/'training'/n/'choice.json')['evaluated']:
            paths.append('validation/'+v['key']+'/runs.json')
    for name in read(o/'training'/net/'choice.json')['rounds']:
        paths.append('imitation/'+name+'/summary.json')
    values = dict(utc=now(),parent=PARENT,root=str(o),code=current(),engine=params(),selected=em,
         inputs={n:sha(o/n) for n in paths},previous=previous,keys=keys,
         arms=['A','B','C'],test=str(src.relative_to(o)),ablation=match['best'],
         libraries={f.name:sha(f) for f in sorted((o/'lib').glob('*.so'))})
    dump(target,values)
    print('LOCKED',values['utc'],net,em['step'],em['sha256'],flush=True)


def check_lock(o):
    verify(o)
    z = read(o/'freeze.json')
    assert z['root']==str(o) and z['parent']==PARENT and z['code']==current() and z['engine']==params()
    assert all(sha(o/k)==v for k,v in z['inputs'].items())
    assert all(sha(o/'lib'/k)==v for k,v in z['libraries'].items())
    assert z['selected']['sha256']==sha(o/z['selected']['weight'])
    return z


def authorize(out,key,group,model):
    o = root()
    z = check_lock(o)
    assert group in z['arms'] and key in z['keys']
    assert out==o/'formal'/key/group and not out.exists()
    if group!='A':
        assert model==o/z['selected']['weight'] and sha(model)==z['selected']['sha256']


def compare(o):
    z = check_lock(o)
    previous = set(z['previous'].values())
    runs = []
    last = z['utc']
    for key in z['keys']:
        init = None
        case = o/'formal'/key
        for arm in z['arms']:
            model = None if arm=='A' else o/z['selected']['weight']
            d = execute(key,arm,case/arm,model,True)
            assert last<=d['start']<=d['end']
            last = d['end']
            runs.append(d)
            if arm=='A':
                init = d['initial']
                assert init['q'] not in previous
                previous.add(init['q'])
            assert d['initial']==init
            if arm!='A':
                audit = audit_policy(case/arm,model,case/arm)
                print('CONTROL_VERIFIED',key,arm,audit,flush=True)
        equal = np.testing.assert_array_equal
        for var in ('settling0','mesh','masks','motion'):
            data = [load(case/a/(var+'.npz')) for a in z['arms']]
            for field,v in data[0].items():
                if var=='motion' and field not in ('j','tip','gap','ids','phase'):
                    continue
                for alt in data[1:]:
                    if var in ('masks','motion'):
                        equal(v[0],alt[field][0])
                    else:
                        equal(v,alt[field])
        members = [outcomes(case/a) for a in z['arms']]
        paired = all(r['initialized'] for r in members)
        dump(case/'pair.json',dict(case=key,start_identical=True,initial=init,comparable=paired,
                                    lock=sha(o/'freeze.json'),order=['A','B','C']))
        print('PAIRED',key,paired,[r['passed'] for r in members],flush=True)
    assert len(runs)==18 and check_lock(o)==z
    dump(o/'formal/runs.json',runs)
    print('COMPARISON_COMPLETE',now(),flush=True)


if __name__=='__main__':
    op = sys.argv[1]
    if op=='test':
        pretest(root(),*sys.argv[2:])
    elif op=='freeze':
        freeze(root(),*sys.argv[2:])
    elif op=='compare':
        compare(root())
    else:
        raise ValueError(op)
