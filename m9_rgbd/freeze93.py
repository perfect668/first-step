"""Seal the exact executable protocol, inputs, binaries and all 20 poses before testing."""
from pathlib import Path
import os,sys,re,time,subprocess,shutil
from common9 import Z,N,R,M,read,dump,rows,sha,hashes,utc,nominal,digest,SENSOR
from queue9 import atomic,lock
from draw93 import generate
from inventory import baseline
from fuse93 import SETTINGS
from optics7 import settings
from offline93 import signature
from resources93 import sample
D=Path(__file__).resolve().parent
F=Z/'freeze.json'
H9=Path(os.environ['H9'])
# These files define the inference boundary, campaigns and M5 + stage scoring.
SOURCES=('controller93.py online93.py rig93.py fuse93.py surface93.cc guard93.cc constraints93.py '
         'verify_grip93.py motion93.py lift_path.py config.json env.sh compile.sh base.json '
         'resources93.py batch93.py freeze93.py draw93.py inventory.py regression93.py paired93.py '
         'clips93.py clipdata93.py forks93.py diagnostic93.py bench93.py evaluate93.py '
         'align93.py offline93.py prior93.py').split()
def code():
    return {k:sha(D/k) for k in SOURCES}
def libraries():
    return dict(**{x.name:sha(x) for x in (Z/'lib').glob('*.so')},
        **{x.name:sha(x) for x in Path(os.environ['M5_LIB']).glob('*.so')})
def unchanged():
    for rel,h in read(Z/'inventory.json')['upstream'].items():
        assert sha(H9/rel.split('/',1)[1])==h,rel
def validate(fast=False):
    data=read(F)
    assert data['sources']==code() and data['lib']==libraries()
    assert data['offline']==signature() and sha(Z/'placements.json')==data['placements']
    assert data['settings']==SETTINGS and data['cameras']==settings()
    assert data['records']==read(Z/'placements.json')['rows']
    if not fast:
        assert generate()[0]==read(Z/'placements.json')
        unchanged()
        assert baseline()==data['baseline']
        for k,v in data['references'].items():assert sha(Z/k)==v,k
    return data
def seal(commit):
    assert re.fullmatch('[a-f0-9]{40}',commit)
    with lock(Z/'freeze.lock'):
        if F.exists():
            rec=validate()
            assert rec['commit']==commit
            print('Existing seal',sha(F))
            return
        assert not (Z/'formal').exists() and not (Z/'clips/history').exists() and not (Z/'prior/comparison').exists()
        assert not (Z/'offline/comparison').exists()
        generated,previous=generate()
        assert generated==read(Z/'placements.json')
        prefix=read(Z/'dev/gpilot/audit/checks.json')
        assert prefix['deep'] and len(prefix['rows'])==6 and prefix['rows'][-1]['prefix']==1
        for g in ('G0','G3'):
            test=read(Z/f'dev/gpilot/tr00_{g}_swap.json')
            assert test['decisions_match'] and test['estimates_equal']
        assert read(Z/'dev/gpilot/tr00_G3_swap.json')['n_verified']==2
        assert read(Z/'dev/gpilot/stock.json')['matched_images']>0
        assert read(Z/'qa/alignment.json')['streams']==84
        assert read(Z/'dev/guard2/run.json')['rules']==SETTINGS
        assert len(rows(Z/'dev/guard2/diagnostic.csv'))==144
        assert len(rows(Z/'inventory.csv'))==152
        for pool,n in [('train',55681),('validation',25634)]:
            assert sum(int(x['n']) for x in rows(Z/('prior_'+pool+'.csv')))==n
        assert SENSOR.is_socket()
        eye=read(Z/'eye.json')
        assert eye['artifacts']==hashes() and eye['batch']==1 and eye['epoch']==34
        unchanged()
        cfg,mesh=nominal()
        files=['inventory.json','inventory.csv','qa/alignment.csv','qa/alignment.json','dedup.json',
               'dev/gpilot/stock.json','dev/gpilot/tr00_G0_swap.json','dev/gpilot/tr00_G3_swap.json',
               'dev/gpilot/audit/checks.json','dev/gpilot/audit/episodes.csv',
               'dev/guard2/matrix.csv','dev/guard2/diagnostic.csv','dev/guard2/run.json',
               'prior_train.csv','prior_validation.csv']
        for g in generated['groups']:
            files.extend([f'dev/gpilot/tr00/{g}/complete.json',f'dev/gpilot{g}/gpu.json'])
        rec=dict(frozen_utc=utc(),commit=commit,baseline=baseline(),sources=code(),lib=libraries(),
                 offline=signature(),settings=SETTINGS,cameras=settings(),clock=dict(hz=120,stride=5,settling=1440),
                 eye={k:eye[k] for k in ('artifacts','source','inference','epoch','bf16','batch','gpu','torch')},
                 topology=digest(mesh['faces']),body=cfg,placements=sha(Z/'placements.json'),records=generated['rows'],
                 protocol=dict(paired=20,groups=generated['groups'],attempts=80,mppi=False,disturb=False,
                    primary='first to_knee call, execution and estimated hold and no finger/shell contact through that tick',
                    strict='primary plus exact ordered two-point linear_edge',full='m5/checks.py without changes'),
                 resources=sample(),references={k:sha(Z/k) for k in files})
        dump(Z/'freeze.draft',rec)
        atomic(F,read(Z/'freeze.draft'))
        validate()
        print('Frozen',sha(F),rec['frozen_utc'])
if __name__=='__main__':
    if sys.argv[1:] and sys.argv[1]!='--check':seal(sys.argv[1])
    else:print('Validated',validate()['commit'],sha(F))
