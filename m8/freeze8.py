"""Pre-commit model, splits, decision rule, sources and scoring before comparison."""
import argparse, datetime, os
from common8 import *

CODE=('common8.py input8.py audit8.py check8.py sampling8.py decode8.py encoder_check8.py '
      'model8.py augment8.py train8.py pilot8.py infer8.py study8.py predict8.py '
      'invariance8.py latency8.py measure8.sh isolation8.py standalone8.sh '
      'actions8.py regrasp8.py metrics8.py coverage8.py visibility8.py visibility8.cc detail8.py freeze8.py').split()
BASELINE=('split.json config/cameras.json evidence/cameras/episodes.csv evidence/cameras/streams.csv '
          'models/online.npz features7.py student7.py common7.py evidence/regions.npz '
          'timeline7.py geometry7.py sample7.py streams7.py optics7.py visible7.cc grip_audit7.py evidence/capture.csv').split()
INPUTS=('dataset.npz train_weights.npz truth.npy episodes.json calibration.json evidence/mesh.npz '
        'evidence/mean_bed.npy evidence/training.json evidence/episodes.csv evidence/decode_fit.csv '
        'evidence/data.json evidence/encoder.json evidence/checks.csv weights/dinov2_vits14_pretrain.pth').split()

def freeze(preflight=False):
    lock=A/'freeze.json'
    if lock.exists():raise FileExistsError('Already frozen. No changes will be made.')
    code={k:sha(E/k) for k in CODE}
    inputs={k:sha(R/k) for k in INPUTS}
    m7={k:sha(M/k) for k in BASELINE}
    tr=read(A/'training.json')
    assert tr['seed']==SEED and all(code[k]==v for k,v in tr['code'].items())
    assert tr['inputs']==dict(mean=sha(A/'mean_bed.npy'),mesh=sha(A/'mesh.npz'),pick=sha(R/'train_weights.npz'),
          dino=DINO_SHA,labels=sha(R/'dataset.npz'),calibration=sha(R/'calibration.json'))
    assert sha(DINO)==DINO_SHA and sha(POLICY)==POLICY_SHA
    assert all(x['different']==0 for x in read(A/'encoder.json')['results'])
    assert set(read(C/'cache.json')['ready'])=={'train','validation'}
    assert not (R/'comparison/inference.json').exists() and not (A/'decode_comparison.csv').exists()
    assert read(R/'episodes.json')==captures()
    assert len(rows(A/'decode_fit.csv'))==134 and len(rows(A/'checks.csv'))==19
    curve=rows(A/'learning.csv')
    best=min(curve,key=lambda e:float(e['mean_mm']))
    win=read(A/'best.json')
    assert int(best['epoch'])==win['epoch']
    assert best['sha256']==win['sha256']==sha(R/'weights/visual.pt')
    for i,row in enumerate(curve,1):
        assert int(row['epoch'])==i and int(row['steps'])==i*1541
        assert row['sha256']==sha(R/f'learn/e{i:02d}.pt')
    if preflight:
        print('PREFLIGHT_OK',len(curve),'epochs so far. Comparison still locked.')
        return
    done=read(A/'trained.json')
    assert done['epochs']==tr['epochs']==len(curve)==50
    assert int(curve[-1]['steps'])==done['steps']==tr['steps']==77050
    assert done['best']==win
    inputs.update({'evidence/'+k:sha(A/k) for k in ['learning.csv','best.json','trained.json']})
    record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),parent=PARENT,
       epoch=win['epoch'],validation_mm=win['mean_mm'],criterion=tr['criterion'],weights=best['sha256'],
       dino=DINO_SHA,policy=POLICY_SHA,calibration=sha(R/'calibration.json'),code=code,inputs=inputs,m7=m7,
       comparison=dict(episodes=18,frames=10727,scenes=6,passes=['ordered RGB','permuted RGB'],pad='none, one independent sample per call',
                       variants=['fixed train mean','same-phase donor','current RGB'],batch=1,
                       aggregation='episodes within scene, unweighted mean over scenes with observations',
                       action='single network call, before MPPI, only features7.IDS replaced',
                       landmarks='60 mm planar radius around successful close, absent otherwise'))
    with lock.open('x',encoding='utf-8') as h:json.dump(record,h,indent=2,allow_nan=False);h.write('\n')
    lock.chmod(0o444)
    print('FROZEN',win['epoch'],win['mean_mm'],record['weights'],sha(lock),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preflight',action='store_true',help='check existing rows without unlocking comparison')
    freeze(p.parse_args().preflight)
