"""Package a consistent read-only snapshot of the M9.2 results for offline audit."""
from pathlib import Path
import base64,csv,json,gzip,os,time,sys,shutil,argparse
from common9 import Z,N,read,sha
from queue9 import lock,atomic,stamp,END
from variant9 import V,root,measurement,LOCK,PRE,cheap
from stream9 import BATCH,BLOCK,DEVS,MODES
from summaryfit9 import rebuild
from alignmentfit9 import selection

def copy(source,destination):
    destination.parent.mkdir(exist_ok=True,parents=True)
    if not destination.exists():shutil.copyfile(source,destination)
    assert sha(source)==sha(destination)

def pack(folder,final=False):
    # Serialize only the short snapshot operation against the advisory writer.
    # Immutable per-case files can be read while another case is simulating.
    with lock(Z/'diary.lock'):
        info=read(Z/'post_progress.json')
        assert info['seal']==cheap()
        if final:assert not info['running'] and not info['issues']
        cases=[]
        for cohort in ('development','supplement'):
            keys=DEVS if cohort=='development' else tuple(f's92_{j:04d}' for j in range(info['batches']*BATCH))
            todo=info['debt'][cohort]
            omit={a for vals in todo.values() for a in vals}
            for key in keys:
                for m in MODES:
                    if '/'.join([cohort,key,m]) not in omit:cases.append((cohort,key,m))
            assert sum(c==cohort for c,_,_ in cases)==info[cohort]['complete']
    copy(LOCK,folder/'lock.json')
    for src in sorted((V/'validation').glob('*')):
        if src.is_file():copy(src,folder/'validation'/src.name)
    if PRE.exists():copy(PRE,folder/'supplement.json')
    for i in range(info['batches']):
        file=f'batch_{i:03d}.json'
        copy(V/'batches'/file,folder/'batches'/file)
    for i in range((info['batches']*BATCH+BLOCK-1)//BLOCK):
        file=f'block_{i:03d}.json'
        copy(V/'blocks'/file,folder/'blocks'/file)
    buckets={}
    for c,k,m in cases:
        p=root(c,k,m);x=measurement(c,k,m)
        item=read(x)
        assert sha(p/'complete.json')==item['row']['receipt']
        if final:
            for f,b in item['files'].items():
                assert (p/f).stat().st_size==b['bytes'] and sha(p/f)==b['sha256'],p/f
        name='development' if c=='development' else f'batch_{int(k[4:])//BATCH:03d}'
        buckets.setdefault(name,[]).append(dict(source=x.read_text(encoding='utf8'),
           receipt=(p/'complete.json').read_text(encoding='utf8'),
           executed=(p/'executed.json').read_text(encoding='utf8'),
           condition=(p/'condition.json').read_text(encoding='utf8')))
    (folder/'records').mkdir(exist_ok=True)
    for key,rows in buckets.items():
        out=folder/'records'/(key+'.json.gz')
        out.write_bytes(gzip.compress(json.dumps(rows,ensure_ascii=False,separators=(',',':')).encode(),compresslevel=6,mtime=0))
    # Counts and missing keys refer to the same acquisition instant as the snapshot.
    snap={k:info[k] for k in ('now','issues','state','running','batches','debt','deadline','seal','capacity')}
    snap['verified_all_server_bytes']=final
    snap['root']=str(Z)
    snap['source']={k:sha(N/k) for k in ['measurefit9.py','pinlog9.py','livefit9.py','alignmentfit9.py','packfit9.py','summaryfit9.py']}
    atomic(folder/'snapshot.json',snap)
    for k,s in selection(folder/'validation').items():
        assert (folder/'validation'/k).read_bytes()==s.encode()
    result=rebuild(folder,True)
    for c in ['development','supplement']:
        for name in ['complete','physical_fail','pairs','by_mode','first_gain','first_loss','passed_gain','passed_loss']:
            assert result[c][name]==info[c][name],(c,name,result[c][name],info[c][name])
    entries=[p for p in sorted(folder.rglob('*')) if p.is_file() and p.name!='SHA256SUMS']
    (folder/'SHA256SUMS').write_text(''.join(sha(f)+'  '+f.relative_to(folder).as_posix()+'\n' for f in entries))
    print('EXPORTED',len(cases),'closed-loop records',len(entries),'files',sum(p.stat().st_size for p in entries),'bytes')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('--final',action='store_true')
    a=p.parse_args()
    assert a.label.isalnum() and time.time()<END
    target=V/'exports'/a.label
    target.mkdir(parents=True,exist_ok=False)
    pack(target,a.final)
