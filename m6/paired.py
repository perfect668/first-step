"""Chronological experiment log and independent M5 A/B launches. Never retry a scored failure."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from lock6 import M, ROOT, sha, read, keep, verify

NAMES = {0:'standard',-20:'minus20',20:'plus20',-10:'minus10',10:'plus10'}
MODES = ('A','B')


def pretest(out):
    t = out/'pretest'
    prior = ROOT/'m5/evidence'
    h = sha(t/'main/raw.npz')
    expected = read(prior/'raw_sha256.json')['main/raw.npz']
    comparison = {f:sha(t/'main'/f)==sha(t/'zero'/f)
                  for f in ('raw.npz','events.json','states.json','settling0.npz')}
    four,solo = [read(t/(k+'.json')) for k in ('four','solo')]
    warm = [x['sha256'] for env in (four,solo) for x in env['trials'][1:]]
    tests = read(t/'zero/tests.json')
    regression = read(t/'restoration.json')
    assert regression['fixture_sha256']==sha(M/'reset_cases.npz')
    assert regression['tests'] and all(r['max_mm']==0 and r['before']==r['after'] for r in regression['tests'])
    info = dict(replay=h,expected=expected,prior_scores=read(prior/'main/scores.json')==read(t/'main/scores.json'),
        zero_equal=comparison,checks=len(tests),regressions=len(regression['tests']),warm_endpoint_identical=len(set(warm))==1,
        solo_ms=float(np.median([k['roll_ms'] for k in solo['trials'][1:]])),
        four_ms=float(np.median([k['roll_ms'] for k in four['trials'][1:]])))
    keep(t/'verification.json',info)
    print('PRETEST',info,flush=True)
    assert h==expected and info['prior_scores'] and all(comparison.values()) and len(tests)>=6
    assert all(row['before']==row['after'] for row in tests)
    assert info['warm_endpoint_identical'] and four['independent'] and four['size']==4


def compare(a,b):
    result = {}
    for file,keys in [('raw.npz',['q','v','tick','j','tip','gap','count']),
                      ('masks.npz',['q','tick','right_calf_gap_m']+[
                       name+'_covered' for name in ('right_calf','other_calf','right_thigh','left_thigh','trunk','face')])]:
        with np.load(a/file) as x,np.load(b/file) as y:
            for key in keys:
                result[file+'_'+key] = bool(np.array_equal(x[key][0],y[key][0]))
    for file in ('mesh.npz','settling0.npz','config.json'):
        result[file] = sha(a/file)==sha(b/file)
    flags = [bool(read(p/'states.json')['S0']['stable']) for p in (a,b)]
    return dict(same=all(result.values()),started=flags,comparable=all(result.values()) and all(flags),
                tests=result,initial_hash=[sha(p/'settling0.npz') for p in (a,b)])


def run(out):
    params = read(out/'lock.json')['params']
    pretest(out)
    seed = params['noise_seed']
    assert params['shifts_mm']==list(NAMES)
    progress = []
    for shift,case in NAMES.items():
        base = out/case
        base.mkdir(exist_ok=False)
        for mode in MODES:
            verify(out)
            args = [sys.executable,'-u',str(M/'run6.py'),str(base/mode),mode,str(shift),
                    '--params',str(M/'m6.json'),'--seed',str(seed)]
            rec = dict(mode=mode,case=case,y_mm=shift,seed=seed,
                      start_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
            progress.append(rec)
            keep(out/'runs.json',progress)
            print('LAUNCH',rec,flush=True)
            with (base/(mode+'.log')).open('w') as f:
                proc = subprocess.run(args,stdout=f,stderr=subprocess.STDOUT)
            rec.update(returncode=proc.returncode,end_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
            keep(out/'runs.json',progress)
            proc.check_returncode()
            rec['result'] = read(base/mode/'result.json')
            keep(out/'runs.json',progress)
            print('FINISH',case,mode,rec['result'],flush=True)
            if shift==0 and mode=='A':
                assert sha(base/mode/'raw.npz')==sha(out/'pretest/main/raw.npz')
        pair = compare(base/'A',base/'B')
        keep(base/'pair.json',pair)
        print('PAIR',case,pair['same'],pair['started'],flush=True)
    verify(out)
    print('PAIRED EXPERIMENT FINISHED',out,flush=True)


if __name__=='__main__':
    args = argparse.ArgumentParser()
    args.add_argument('output',type=Path)
    args.add_argument('--pretest',action='store_true')
    opt = args.parse_args()
    (pretest if opt.pretest else run)(opt.output)
