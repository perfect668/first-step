"""Prepare bounded evidence bundles and a content index. Never exports weights,
raw trajectories, sockets or server logs. Run after independent evaluation.
"""
from pathlib import Path
from collections import Counter
import argparse,datetime,hashlib,os,tarfile,json,sys
from common9 import BASE,Z,O,R,RGBD,FILES,read,rows,load,table,dump,sha
from freeze93 import validate,H9,D
from queue9 import lock,atomic

S=Z/'summary'
STORE=Z/'archive'
ROOTS={'Z':Z,'M7':O,'CONTROL':RGBD/'rig-v2/control','M8':R,'M9':H9,'GIT':BASE,
       'M5_LIB':Path(os.environ['M5_LIB'])}

def design():
    seal=validate()
    paths=set(seal['references'])
    paths.update(('freeze.json','prior_comparison.csv','placements.json','placements.csv','dev/train_choice.csv'))
    paths.update('dev/gpilot/audit/'+t for t in ('timing.csv','timing_episodes.csv','timing_probes.csv'))
    paths.update('dev/'+p+'/'+f for p in ('sweep2','mix2') for f in ('summary.csv','method.json'))
    paths.update('dev/'+p+'/'+f for p in ('protected','geometry') for f in ('spec.json','iterative_summary.csv'))
    paths.update('dev/'+p+'/'+f for p in ('guard3','history_review') for f in ('diagnostic.csv','matrix.csv','run.json'))
    paths.update('summary/clips/'+f for f in ('meta.json','classifications.csv','matrix.csv','geometry.csv','sensitivity.csv','sensitivity_detail.csv'))
    for name in paths:assert (Z/name).is_file(),name
    return sorted(paths)

def offline():
    ref=read(S/'offline/aggregate.json')
    assert ref['frames']==92042 and ref['episodes']==152 and not ref['preview']
    paths=['summary/offline/aggregate.json']
    for k,v in ref['tables'].items():
        fn=S/'offline'/(k+'.csv')
        assert v['sha']==sha(fn)
        paths.append(str(fn.relative_to(Z)))
    return paths

def sources():
    records=[]
    def keep(root,rel,ref=None):
        p=ROOTS[root]/rel
        assert p.is_file(),p
        h=sha(p)
        if ref is not None:assert h==ref,p
        records.append(dict(root=root,file=str(rel),bytes=p.stat().st_size,sha256=h))
    a=read(Z/'inventory.json')
    for key,path in FILES.items():
        root='GIT' if path.is_relative_to(BASE) else 'M8'
        keep(root,path.relative_to(ROOTS[root]),a['weights'][key])
    for fn,h in a['m8'].items():
        if fn not in ('weights/dinov2_vits14_pretrain.pth','calibration.json'):keep('M8',fn,h)
    for fn,h in a['upstream'].items():keep('M9',fn.split('/',1)[1],h)
    keep('GIT','m7/split.json',read(Z/'placements.json')['comparators']['m7_hash'])
    for fn,h in read(Z/'placements.json')['comparators']['blocks'].items():keep('M9','revision/blocks/'+fn,h)
    m7=rows(Z/'inventory.csv')
    assert len(m7)==152
    seal=read(Z/'freeze.json')
    for fn,h in seal['lib'].items():
        if (Z/'lib'/fn).is_file():keep('Z','lib/'+fn,h)
        else:keep('M5_LIB',fn,h)
    for j,x in enumerate(m7):
        path=Path(x['episode'])
        cap=path/'capture_complete.json'
        keep('CONTROL',cap,x['receipt'])
        for rel,h in read(ROOTS['CONTROL']/cap)['files'].items():keep('CONTROL',path/rel,h)
        for file,ref in [('frames.npz','frames_sha'),('events.json','events_sha')]:
            keep('M7',path/file,x[ref])
        keep('M8',f'visibility/{j:03d}.npz',x['visibility_sha'])
        if j%25==0:print('source',j,flush=True)
    for sub in ('validation','comparison'):keep('M8',sub+'/prediction.npy')
    keep('M8','evidence/decode_comparison.csv')
    for item in ('dev/m91/ledger.json','post_progress.json'):
        if not any(r['root']=='M9' and r['file']==item for r in records):keep('M9',item)
    assert len(records)==len(set((r['root'],r['file']) for r in records))
    table(S/'inputs.csv',records)
    dump(S/'paths.json',{k:str(v) for k,v in ROOTS.items()})
    print('hashed',len(records),'input files',sum(r['bytes'] for r in records),'bytes')

def server_files():
    print('Building result file index',flush=True)
    seal=sha(Z/'freeze.json')
    records=[]
    def keep(path,h=None):
        assert path.is_relative_to(Z) and path.is_file()
        v=sha(path)
        if h is not None:assert h==v,path
        records.append(dict(file=str(path.relative_to(Z)),bytes=path.stat().st_size,sha256=v))
    for row in rows(S/'offline/manifest.csv'):
        pool,idx=row['pool'],'%03d'%int(row['idx'])
        off=Z/'offline'/pool/idx
        red=Z/'reduced'/pool/idx
        u=read(off/'complete.json')
        a=read(red/'complete.json')
        assert a['input']==row['archive']
        keep(off/'complete.json',row['archive'])
        keep(red/'complete.json',row['reduction'])
        keep(Z/'prior'/pool/(idx+'.npy'),u['prior'])
        keep(Z/'prior'/pool/(idx+'.json'))
        keep(off/'diagnostic.npz',u['info'])
        keep(off/'meshes.zst',u['archive'])
        keep(red/'coverage.csv',a['coverage'])
        keep(red/'errors.npz',a['errors'])
    for r in read(S/'episodes.json'):
        p=Z/'formal'/r['key']/r['group']
        finished=read(p/'complete.json')
        assert finished['seal']==seal
        keep(p/'complete.json',r['proof'])
        for file,h in finished['files'].items():keep(p/file,h)
        for im in read(p/'acquire.json')['render']:
            if im.get('archive'):keep(p/'images'/(str(im['tick'])+'.zst'),im['archive'])
        keep(Z/'reaudit'/r['key']/(r['group']+'.json'))
        keep(Z/'rerender'/r['key']/(r['group']+'.json'))
    for name in ['clips','dev/history_review','dev/guard2','dev/gpilot/tr00','qa']:
        for p in sorted((Z/name).rglob('*')):
            if p.is_file() and p.suffix not in ('.lock','.part'):keep(p)
    for name in ['summary/timing_frames.csv','summary/online/frames.csv']:keep(Z/name)
    for folder in ['overlays','media']:
        for p in sorted((Z/folder).rglob('*')):
            if p.is_file() and p.suffix in ('.png','.json','.mp4','.jpg') and '.part.' not in p.name:keep(p)
    attempts=[]
    for p in sorted((Z/'attempts').glob('*/*/try_*/attempt.json')):
        meta=read(p)
        assert meta['seal']==seal
        keep(p)
        gpu=p.parent/'resources.json'
        if gpu.exists():
            e=read(gpu)
            meta.update(monitor=sha(gpu),peak_MiB=e['peak_MiB'],samples=e['n'],min_bytes=e['min_bytes'],
                        sensor_errors=len(e['sensors_failed']))
            keep(gpu)
        attempts.append(meta)
    success=[(r['id'],r['group']) for r in attempts if r['outcome']=='complete']
    assert len(success)==len(set(success))==80
    assert len(records)==len(set(r['file'] for r in records))
    ordered=sorted(records,key=lambda x:x['file'])
    table(S/'server_files.csv',ordered)
    table(S/'attempts.csv',attempts)
    print('hashed',len(records),'files',sum(r['bytes'] for r in records),flush=True)

def results():
    assert read(Z/'progress.json')['n']==80 and len(rows(S/'episodes.csv'))==80
    assert len(rows(S/'checks.csv'))==120 and len(rows(S/'reaudit.csv'))==80
    assert (S/'inputs.csv').exists() and (S/'server_files.csv').exists()
    paths=['progress.json']
    for p in [*S.glob('*'),*(S/'online').glob('*')]:
        if p.suffix in ('.csv','.json') and p.name not in ('timing_frames.csv','frames.csv'):
            paths.append(str(p.relative_to(Z)))
    for x in rows(S/'episodes.csv'):
        paths.append('formal/'+x['key']+'/'+x['group']+'/complete.json')
    return paths

def images():
    dest=[]
    plates=rows(S/'plates.csv')
    for x in plates:
        loc=Z/'overlays'/x['name']
        assert sha(loc.with_suffix('.png'))==x['png'] and sha(loc/'evidence.json')==x['proof']
        dest.extend(['overlays/'+x['name']+'.png','overlays/'+x['name']+'/evidence.json'])
    # The two examples share a placement but not the terminal camera view.
    for x in plates[:2]:
        ref='overlays/'+x['name']
        dest.extend(ref+'/'+f for f in read(Z/ref/'evidence.json')['png'])
    for r in rows(S/'movies.csv'):
        p='media/'+r['key']+'.json'
        assert sha(Z/p)==r['meta']
        dest.append(p)
        jpg='media/'+r['key']+'.jpg'
        assert sha(Z/jpg)==r['poster']
        dest.append(jpg)
    return dest

def bundle(tag,paths):
    assert not any(Path(p).is_absolute() or '..' in Path(p).parts for p in paths)
    assert len(set(paths))==len(paths)
    target=STORE/(tag+'.tar.gz')
    temp=STORE/(tag+'.part')
    data=[]
    with tarfile.open(temp,'w:gz',compresslevel=5) as archive:
        for name in sorted(paths):
            f=Z/name
            assert f.is_file() and not f.is_symlink() and f.suffix in ('.json','.png','.csv','.jpg')
            archive.add(f,arcname=name,recursive=False)
            data.append(dict(file=name,bytes=f.stat().st_size,sha256=sha(f)))
    temp.replace(target)
    digest=sha(target)
    atomic(STORE/(tag+'.json'),dict(files=data,archive=target.name,sha256=digest,bytes=target.stat().st_size))
    print(tag,len(data),target.stat().st_size,digest,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('tasks',nargs='+',choices=['design','offline','sources','results','images','server','all'])
    tasks=p.parse_args().tasks
    if 'all' in tasks:tasks=['design','offline','sources','server','results','images']
    STORE.mkdir(exist_ok=True)
    for tag in tasks:
        with lock(STORE/(tag+'.lock')):
            if tag=='sources':sources()
            elif tag=='server':server_files()
            else:bundle(tag,globals()[tag]())
if __name__=='__main__':main()
