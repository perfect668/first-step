"""One finite CPU job after capture + formal trials. Seal only a complete verified delivery."""
import shutil,tarfile,os,sys,time,argparse,subprocess
from pathlib import Path
from common9 import Z,N,TESTS,ARMS,KEYS,sha,read,dump,utc
from queue9 import atomic,lock,stamp,HALT
from integrity9 import index
from summary9 import readrows

def copy(from_,to):
    if to.exists():
        if sha(from_)!=sha(to):raise RuntimeError(('different copy',from_,to))
        return
    to.parent.mkdir(exist_ok=True,parents=True)
    temp=to.with_name(to.name+'.part')
    shutil.copyfile(from_,temp)
    assert sha(temp)==sha(from_)
    temp.replace(to)

def media(dest):
    out=dest/'media'
    out.mkdir(exist_ok=True,parents=True)
    for test in TESTS:
        parent=Z/'media'/test
        for p in sorted(parent.glob('m9_*.json')):
            entry=read(p)
            if 'video' not in entry:continue
            prefix='' if test=='normal' else 'disturb_'
            movie=p.with_suffix('.mp4')
            assert sha(movie)==entry['video']['sha256']
            copy(movie,out/(prefix+movie.name))
            copy(p,out/(prefix+p.name))
            ks={entry.get(x) for x in ('close','first','last')}
            if 'end_ticks' in entry:
                ks.update([1815,4965,5420,*entry['end_ticks']])
                for g in ARMS:
                    events=read(Z/test/entry['case']/g/'events.json')
                    ks.update(e['tick'] for e in events if e['event'] in ('close','release'))
            for f in sorted(parent.glob(p.stem+'_*.jpg')):
                s=f.stem[len(p.stem)+1:]
                if not s.isdigit():continue
                if ('end_ticks' in entry and int(s) not in ks) or s=='preview':continue
                copy(f,out/(prefix+f.name))
    for n in ('m9_00','m9_00_close','m9_03','m9_00_observation'):assert (out/(n+'.mp4')).exists()
    for d in (Z/'samples').rglob('*'):
        if d.is_file():copy(d,dest/'samples'/d.relative_to(Z/'samples'))
    assert (dest/'samples/receipt.json').is_file()
    if (Z/'contact/contact.json').is_file():
        for name in ('contact.json','contact.csv','section.jpg'):
            copy(Z/'contact'/name,dest/'contact'/name)
    return sorted(f.name for f in out.glob('*.mp4'))

def pack(dest,filename):
    # Media already transferred and checked separately. Avoid repeating them
    # over a slow SSH link. The manifest covers every file of both transfers.
    tmp=filename.with_suffix('.part')
    with tarfile.open(tmp,'w:gz',compresslevel=4) as f:
        for p in sorted(dest.iterdir()):
            if p.is_file():f.add(p,arcname='evidence/'+p.name)
        for base in ['RESULTS.md','review.html']:f.add(dest.parent/base,arcname=base)
    tmp.replace(filename)
    return dict(name=filename.name,bytes=filename.stat().st_size,sha256=sha(filename))

def run(is_test=False):
    root=Z/'export_preview' if is_test else Z
    root.mkdir(exist_ok=True,parents=True)
    finish=root/'completed_m9.json'
    if finish.exists() and not is_test:
        print('SEALED',read(finish));return
    if time.time()>=HALT-60:raise RuntimeError('deadline')
    if not is_test:
        required=[f'{t}/{k}/{g}' for t in TESTS for k in KEYS for g in ARMS]
        for sub,file in [('','complete.json'),('cameras','capture.json'),('measures','report.json')]:
            missing=[name for name in required if not (Z/sub/name/file).exists()]
            if missing:raise RuntimeError((file,'missing',missing))
        for t in TESTS:
            for k in KEYS:assert (Z/'pairs'/t/(k+'.json')).is_file()
    print('COLLECT',stamp(),root,flush=True)
    target=root/'evidence'
    target.mkdir(parents=True,exist_ok=True)
    if is_test:
        for d in (Z/'evidence/development').rglob('*'):
            if d.is_file():copy(d,target/d.relative_to(Z/'evidence'))
    from freeze9 import verify as frozen
    assert frozen()==sha(Z/'evidence/freeze.json')
    from bundle9 import release
    with lock(Z/'locks/bundle.lock'):release(target,is_test)
    from alignment9 import run as compare_grips
    compare_grips(target,is_test,True)
    films=media(target)
    print('FILMS',films,flush=True)
    from verify9 import verify
    verify(target,is_test,True)
    from review9 import render
    from report9 import generate
    generate(target,root/'RESULTS.md',is_test)
    render(target,root/'review.html',is_test)
    checks=index(target,True)
    pkg=pack(target,root/'tables_m9.tgz')
    rec=dict(status='preview' if is_test else 'verified',time=stamp(),seal=sha(target/'freeze.json'),
           tables=pkg,media=films,integrity=checks,report=sha(root/'RESULTS.md'),review=sha(root/'review.html'),
           episodes=len(readrows(target/'episodes.csv')),summaries=sha(target/'summary.json'))
    atomic(finish,rec)
    print('READY',rec,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--preview',action='store_true')
    args=ap.parse_args()
    with lock(Z/'locks/publication.lock'):run(args.preview)
