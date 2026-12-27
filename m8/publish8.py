"""Build the M8 review set. No model fitting, threshold selection or network access."""
import argparse, shutil, datetime
from common8 import *
from page8 import build

def keep(base,files):
    return {str(k.relative_to(base)).replace('\\','/'):dict(sha256=sha(k),bytes=k.stat().st_size)
            for k in sorted(files) if k.is_file()}

def archive(extra_log):
    freeze=read(A/'freeze.json')
    assert sha(R/'weights/visual.pt')==freeze['weights']
    for name in ('demo','validation','comparison'):
        source=R/name
        proof=read(source/'inference.json')
        assert proof['training_sha']==freeze['weights'] and proof['batch']==1
        dest=A/name
        dest.mkdir(exist_ok=True,parents=True)
        for path in sorted(source.iterdir()):
            if not path.is_file() or path.suffix not in ('.csv','.json','.npz'):continue
            if name=='validation' and path.name in ('action_steps.csv','actions.npz','checkpoints.npz'):continue
            if name=='demo' and path.name in ('checkpoints.npz','coverage.npz'):continue
            shutil.copyfile(path,dest/path.name)
    if extra_log:
        lines=Path(extra_log).read_text(encoding='utf8').splitlines()
        logs=[r for r in lines if r.startswith(('START ','VALIDATION_READY ','VALID ','TRAINING_OK ')) or ' epoch ' in r and ' step ' in r and ' img/s ' in r]
        assert any(r.startswith('TRAINING_OK ') for r in logs)
        (A/'training.log').write_text('\n'.join(logs)+'\n',encoding='utf8')
    # Cache and preliminary variants are intentionally outside this manifest.
    selected=[f for f in R.rglob('*') if f.relative_to(R).parts[0] not in ('trial','evidence') and
              f.is_file() and f.name!='resume.pt' and not f.name.endswith('.tmp')]
    store=keep(R,selected)
    assert 'weights/visual.pt' in store and 'comparison/prediction.npy' in store
    assert store['weights/visual.pt']['sha256']==freeze['weights']
    assert len([k for k in store if k.startswith('visibility/') and k.endswith('.npz')])==152
    existing=[BASE/'m5'/k for k in ['regrasp.py','score.py','screen.py','motion.py','pinch.py','vertical.cc','intersect.cc']]
    cfg=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),parent=PARENT,root=str(R),
        server_code=str(E),m7=str(O),sensors=str(RGBD),engine=str(Path(os.environ['VIRTUAL_ENV'])),
        training_interpreter=os.environ['TRAIN_PY'],weights={k:dict(path=str(R/k),**store[k])
            for k in ('weights/visual.pt','weights/dinov2_vits14_pretrain.pth')},
        paper=dict(url='https://arxiv.org/pdf/2606.24552v2#page=15',
                   sha256='29d3e5b8bfb8d66815e2dfbb06230fa4e321b50e75cb5eba8827c61a95067266'),
        retained=store,lib=keep(O,(O/'lib').glob('*.so')),m5=keep(BASE,existing),
        source_masks=sha(M/'evidence/regions.npz'),online=sha(POLICY),
        excluded=['development trials','rebuildable RGB8 cache','optimizer recovery checkpoint','review set has a separate checksum manifest'])
    dump(A/'archive.json',cfg)
    build(A)
    print('PUBLISHED',len(store),'retained',sum(a['bytes'] for a in store.values()),'bytes',flush=True)
    print('EVIDENCE',sum(p.stat().st_size for p in A.rglob('*') if p.is_file()),'bytes',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training-log',type=Path)
    archive(p.parse_args().training_log)
