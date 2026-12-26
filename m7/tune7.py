"""Reproducible training, closed-loop selection, and paired input ablation."""
import argparse,csv,os,sys,subprocess
from pathlib import Path
import numpy as np
from common7 import root,read,dump,sha,load,teacher,table,HERE,digest,STAGES,REMOVE
from series7 import validation,imitate
from measure7 import outcomes,counts
from lock7 import verify,now


def run_training(o,name,settings,rounds,blind):
    p = o/'training'/name
    cmd = [os.environ['TRAIN_PY'],'-Bu',str(HERE/'train7.py'),name]
    for k,v in settings.items():
        cmd += ['--'+k]+[str(z) for z in (v if isinstance(v,list) else [v])]
    if rounds:
        cmd.extend(['--dagger',*rounds])
    if blind:
        cmd.append('--blind')
    if not (p/'training.json').is_file():
        print('TRAINING',now(),cmd,flush=True)
        subprocess.run(cmd,check=True)
    info = read(p/'training.json')
    assert info['settings']==dict(settings,name=name,dagger=rounds,blind=blind,pilot=False)
    assert all(v==sha(HERE/k) for k,v in info['code'].items())
    return info


def assessment(o,name,step):
    p = o/'training'/name
    net = p/f'step{step}.npz'
    info = read(p/'training.json')
    assert sha(net)==info['checkpoints'][str(step)]['sha256']
    key = name+str(step)
    validation(o,key,net)
    work = o/'validation'/key
    rows = [outcomes(work/k,teacher(k)) for k in read(o/'dataset.json')['validation']]
    table(work/'results.csv',rows)
    summary = counts(rows)
    with (p/'metrics.csv').open(encoding='utf-8') as f:
        errors = {z['phase']:float(z['mean_mm']) for z in csv.DictReader(f)
                  if int(z['step'])==step and z['split']=='validation'}
    release = [r[s+'_release_offset_mm'] for r in rows for s in ['S1','S2']
               if s+'_release_offset_mm' in r]
    rank = [summary['passed'],summary['effective'],summary['uncovered'],-summary['collision'],
            len(release),-float(np.mean(release)) if release else 0.,-errors['all'],-step]
    record = dict(name=name,step=step,sha256=sha(net),key=key,weight=str(net.relative_to(o)),
                  validation=summary,val_error_mm=errors,rank=rank,utc=now())
    print('RANK',key,rank,flush=True)
    dump(work/'assessment.json',record)
    return record


def tune(o,name,rounds,setting=None,blind_match=None):
    protocol = read(HERE/'protocol7.json')
    settings = protocol['default'] if setting is None else setting
    blind = blind_match is not None
    original = read(o/'training'/blind_match/'choice.json') if blind else None
    if blind:
        settings,rounds = original['settings'],original['rounds']
    info = run_training(o,name,settings,rounds,blind)
    options = sorted(set(settings['save']+[settings['steps']]))
    if blind:
        other = read(o/'training'/blind_match/'training.json')
        for k in ('indices','initial','training','validation','counts','order','n_parameters','code'):
            assert other[k]==info[k],k
        options = [original['best']['step']]
    assessed = [assessment(o,name,v) for v in options]
    best = max(assessed,key=lambda x:x['rank'])
    result = dict(utc=now(),protocol=sha(HERE/'protocol7.json'),settings=settings,rounds=rounds,
                  blind_match=blind_match,evaluated=assessed,best=best)
    p = o/'training'/name/'choice.json'
    if not p.is_file():
        dump(p,result)
    else:
        assert read(p)['best']['sha256']==best['sha256']
    print('SELECTED',name,best['weight'],best['rank'],flush=True)
    return best


def student_round(o,name,base):
    chosen = read(o/'training'/base/'choice.json')['best']
    model = o/chosen['weight']
    assert sha(model)==chosen['sha256']
    imitate(o,name,model)
    rows = []
    for k in read(o/'dataset.json')['train']:
        d = o/'imitation'/name/k
        r = outcomes(d,teacher(k))
        r['queries'],r['valid'],r['invalid'] = 0,0,0
        if (d/'labels.npz').is_file():
            lab,a = [load(d/n) for n in ('labels.npz','network.npz')]
            for key in ['tick','obs','phase','cursor']:
                np.testing.assert_array_equal(lab[key],a[key])
            np.testing.assert_array_equal(lab['student'],a['action'])
            np.testing.assert_array_equal(lab['before'],lab['after'])
            issued = np.isfinite(a['issued']).all(1)
            np.testing.assert_array_equal(a['issued'][issued],a['action'][issued])
            good = lab['valid']
            assert np.isfinite(lab['label'][good]).all() and np.isnan(lab['label'][~good]).all()
            assert (lab['remaining'][good]<=lab['error'][good]+3.e-8).all()
            r.update(queries=len(good),valid=int(good.sum()),invalid=int((~good).sum()),
                     issued_valid=int((issued&good).sum()),
                     corrected=int((good&(lab['error']>1.e-6)).sum()),
                     reasons_invalid=' '.join(sorted(set(lab['why'][~good]))))
            if good.any():
                r['mean_deviation_mm'] = float(lab['error'][good].mean()*1.e3)
                r['mean_after_mm'] = float(lab['remaining'][good].mean()*1.e3)
        rows.append(r)
    table(o/'imitation'/name/'results.csv',rows)
    z = {k:sum(r.get(k,0) for r in rows) for k in ('queries','valid','invalid','issued_valid','corrected')}
    dump(o/'imitation'/name/'summary.json',dict(before=chosen,outcomes=counts(rows),labels=z,utc=now()))
    print('EPISODE_LABELS',name,z,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('op',choices=['tune','collect','blind'])
    p.add_argument('name')
    p.add_argument('source',nargs='*')
    p.add_argument('--recipe',type=Path)
    a = p.parse_args()
    o = root()
    verify(o)
    if a.op=='tune':
        tune(o,a.name,a.source,read(a.recipe) if a.recipe else None)
    elif a.op=='collect':
        student_round(o,a.name,*a.source)
    else:
        tune(o,a.name,[],blind_match=a.source[0])
