"""Thin tables & auditable binary witnesses. Never package controller inputs from reserves for reuse."""
import os,sys,io,csv,gzip,json,argparse,shutil,zipfile
import numpy as np
from common9 import *
from summary9 import summary,CRITERIA
from impact9 import run as push
from queue9 import atomic,lock

def textrows(data):
    keys=list(dict.fromkeys(k for r in data for k in r))
    stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=keys,lineterminator='\n')
    w.writeheader()
    w.writerows(data)
    return stream.getvalue().encode()

def save_table(folder,name,data):
    raw=textrows(data)
    if name.endswith('.gz'):raw=gzip.compress(raw,compresslevel=6,mtime=0)
    (folder/name).write_bytes(raw)

def write(z,k,data):
    p=zipfile.ZipInfo(k)
    p.compress_type=zipfile.ZIP_DEFLATED if k.endswith('.json') else zipfile.ZIP_STORED
    p.external_attr=(0o100644<<16)
    z.writestr(p,data)

def thin(v):
    return json.dumps(v,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()

def extra(dst,x):
    out=dict(x)
    a,b=[read(dst/name/x['key']/x['group']/'report.json')['actions'] for name in TESTS]
    if not x['applied']:return out
    m={(r['tick'],r['phase'],r['cursor']):r for r in a if r['tick']>=x['origin_tick']}
    values=[]
    traj=[]
    for r in b:
        j=m.get((r['tick'],r['phase'],r['cursor']))
        if not j:continue
        if r.get('next_mm') is not None and j.get('next_mm') is not None:
            values.append(r['next_mm']-j['next_mm'])
        if j['issued'] and r['issued']:
            traj.append(np.linalg.norm([j[f'issue_{a}_mm']-r[f'issue_{a}_mm'] for a in 'xyz']))
    return dict(out,n_paired_predictions=len(values),
         extra_pred_mm=float(np.mean(values)) if values else None,
         n_paired_actions=len(traj),mean_command_delta_mm=float(np.mean(traj)) if traj else None)

def release(output,partial=False,skip_media=False):
    assert sha(Z/'freeze.json')==sha(Z/'evidence/freeze.json')
    output.mkdir(parents=True,exist_ok=True)
    if output!=Z/'evidence':shutil.copyfile(Z/'freeze.json',output/'freeze.json')
    work=Z/'measures'
    push()
    episodes=[];impacts=[];hashes=[];rig=[];allsets={}
    arr={'observations.csv.gz':'sensors','actions.csv.gz':'actions','grips.csv':'grips','spread_checks.csv':'spread'}
    sample={n:[] for n in arr}
    seal=sha(Z/'freeze.json')
    with zipfile.ZipFile(output/'witness.zip','w') as za:
        for t in TESTS:
            for key in KEYS:
                for g in ARMS:
                    path=f'{t}/{key}/{g}'
                    p=work/path
                    if not (p/'report.json').exists():
                        if partial:continue
                        raise FileNotFoundError(p)
                    r=read(p/'report.json')
                    ep=r.pop('episode')
                    assert ep['key']==key and ep['group']==g and ep['test']==t
                    orig=Z/path
                    meta=read(orig/'complete.json')
                    assert meta['seal']==seal and ep['receipt']==sha(orig/'complete.json')
                    before=read(orig/'executed.json')
                    assert before['start']>=read(Z/'freeze.json')['created_epoch']
                    fixed=dict(test=t,key=key,group=g)
                    episodes.append(ep)
                    for filename,k in arr.items():
                        for item in r.pop(k):sample[filename].append(dict(**fixed,**item))
                    for rel,h in meta['files'].items():
                        hashes.append(dict(path=path+'/'+rel,bytes=(orig/rel).stat().st_size,sha256=h))
                    hashes.append(dict(path=path+'/complete.json',bytes=(orig/'complete.json').stat().st_size,sha256=ep['receipt']))
                    r.update(times=before,verdict=meta['result'],s0_pose=read(orig/'condition.json')['scene'],
                             audit={k:v for k,v in read(orig/'audit.json').items() if k!='hits'})
                    events=read(orig/'events.json')
                    r.update(stopped=[e for e in events if e['event']=='stopped'],
                             freed=[e for e in events if e['event']=='freed'],
                             scans=[dict(tick=e['tick'],selected=e['selected'] is not None)
                                 for e in read(orig/'observer.json') if e['event']=='rescan'])
                    write(za,path+'/complete.json',(orig/'complete.json').read_bytes())
                    write(za,path+'/witness.json',thin(r))
                    for file in ['states.npz','inputs.npz']:
                        if (p/file).is_file():write(za,path+'/'+file,(p/file).read_bytes())
                    cam=Z/'cameras'/path/'capture.json'
                    if not cam.exists() and not (partial or skip_media):raise FileNotFoundError(cam)
                    if cam.exists():
                        cap=read(cam)
                        assert cap['source']==meta['files']['frames.npz']
                        assert cap['live_verified']==(ep['observations'] if g in 'CD' else 0)
                        assert cap['frames']==1+(ep['last_tick']-1440)//5
                        assert all(x['missing']==x['missing_at_control']==0 for x in cap['clocks'].values())
                        rig.append(dict(**fixed,n=cap['frames'],last=cap['last'],live_matched=cap['live_verified'],
                             frames_sha=cap['source'],receipt=sha(cam),blocks=' '.join(b['id'] for b in cap['blocks'])))
                        for f in sorted(cam.parent.iterdir()):
                            if f.is_file():hashes.append(dict(path=str(f.relative_to(Z)),bytes=f.stat().st_size,sha256=sha(f)))
                        for b in cap['blocks']:
                            if b['id'] in allsets:continue
                            allsets[b['id']]=1
                            folder=Z/'cameras/blocks'/b['id']
                            proof=read(folder/'proof.json')
                            assert len(proof['streams'])==4 and all(v['decoded']==v['frames']==len(proof['ticks'])
                                  for v in proof['streams'].values())
                            for file,h in dict(proof['files'],**{'proof.json':sha(folder/'proof.json')}).items():
                                f=folder/file
                                hashes.append(dict(path=str(f.relative_to(Z)),bytes=f.stat().st_size,sha256=h))
                    if t=='disturb':
                        marker=work/'impact'/(key+'_'+g+'.json')
                        if not marker.is_file() and partial:continue
                        item=extra(work,read(marker))
                        impacts.append(item)
                        if item['applied']:write(za,'impact/'+marker.stem+'.npz',marker.with_suffix('.npz').read_bytes())
    if not partial:assert len(episodes)==160 and len(impacts)==80
    for name,rows in sample.items():save_table(output,name,rows)
    save_table(output,'episodes.csv',episodes)
    save_table(output,'capture.csv',rig)
    if impacts:save_table(output,'impact.csv',impacts)
    specs=[(Z/'freeze.json','freeze.json'),(Z/'lib/separate9.so','lib/separate9.so')]
    for path,rel in specs:
        hashes.append(dict(path=rel,bytes=path.stat().st_size,sha256=sha(path)))
    # Freeze the source records of the development checks as well. Exclude
    # future interventions, all in-progress log files, sockets and locks.
    for prefix in ['dev/first','dev/first_gap','dev/old','dev/probes','dev/positive','pairs']:
        for f in sorted((Z/prefix).rglob('*')):
            if f.is_file() and f.suffix not in ('.part','.lock','.tmp'):
                hashes.append(dict(path=str(f.relative_to(Z)),bytes=f.stat().st_size,sha256=sha(f)))
    for rel in ['cameras/rig.json','queue/test.json','dev/gap9.log','eye.json']:
        f=Z/rel
        if f.is_file():hashes.append(dict(path=rel,bytes=f.stat().st_size,sha256=sha(f)))
    assert len(set(r['path'] for r in hashes))==len(hashes)
    save_table(output,'server_files.csv.gz',sorted(hashes,key=lambda r:r['path']))
    dump(output/'archive.json',dict(root=str(Z),entries=len(hashes),inputs={k:dict(path=str(path),
         bytes=path.stat().st_size,sha256=sha(path)) for k,path in FILES.items()},stored_rgbd_blocks=len(allsets),
         libraries={str(p):sha(p) for p in [Z/'lib/separate9.so',*[Path(os.environ['M5_LIB'])/n for n in ('depth.so','intersect.so','vertical.so')]]},
         server_files_sha=sha(output/'server_files.csv.gz'),receipt='per-file SHA-256, relative to root'))
    from gates9 import gates
    gates(output,True)
    from timeline9 import timeline
    timeline(output,episodes)
    stats,pairs=summary(output,partial)
    save_table(output,'pairs.csv',pairs)
    dump(output/'summary.json',stats)
    counts=[];times=[]
    for t in TESTS:
        for g,item in stats[t]['groups'].items():
            for k in CRITERIA:counts.append(dict(test=t,group=g,stage=k,**item['stages'][k]))
            for k,r in item['time'].items():times.append(dict(test=t,group=g,measure=k,**r))
    save_table(output,'stages.csv',counts)
    save_table(output,'timing.csv',times)
    print('BUNDLE',output,len(episodes),len(pairs),len(impacts),len(rig),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--preview',action='store_true')
    a.add_argument('--skip-photos',action='store_true')
    flags=a.parse_args()
    if not flags.preview and (Z/'completed_m9.json').exists():raise SystemExit('M9 evidence already sealed')
    with lock(Z/'locks/bundle.lock'):
        release(Z/('preview' if flags.preview else 'evidence'),flags.preview,flags.skip_photos)
