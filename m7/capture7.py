"""Offline perspective acquisition, one real world only. Never advances EnJade."""
from pathlib import Path
import argparse,os,time,re,shutil,sys,subprocess,hashlib
from concurrent.futures import ProcessPoolExecutor
from common7 import read,dump,sha,HERE,BASE,root,digest,PARENT
import numpy as np
from optics7 import Render,settings,CONFIG
from streams7 import DepthWriter,RGBWriter,ffmpeg
from timeline7 import schedule,timeline,labels
from lock7 import now


def archive(o):
    return Path(os.environ.get('RGBD',o.parent/(o.name+'_rgbd'))).resolve()


def episodes(o):
    for name in ['teacher','pilot','imitation','validation','pretest','formal']:
        for record in sorted((o/name).rglob('record.json')):
            if (record.parent/'condition.json').is_file():
                yield str(record.parent.relative_to(o))


def files(p):
    return {str(x.relative_to(p)):sha(x) for x in sorted(p.rglob('*')) if x.is_file() and
            x.name!='capture_complete.json'}


def sources(p,native=False):
    names = ['initial.json','mesh.npz','config.json','record.json','motion.npz','frames.npz',
             'condition.json','events.json','steps.npz','network.npz','labels.npz','result.json']
    if native:
        names.extend(['raw.npz','q120.zst','q120.json'])
    return {n:sha(p/n) for n in names if (p/n).is_file()}


def location(out,version,mode,key,ticks):
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9._-]*',version):
        raise ValueError(version)
    name = mode if ticks is None else mode+'-%d-%d'%tuple(ticks)
    if Path(key).is_absolute() or '..' in Path(key).parts:
        raise ValueError(key)
    return out/version/name/key


def material(cfg,src,model):
    c = read(src/'config.json')
    care = Path(c['care_root'])
    names = ['assets/h1/controller07.urdf','assets/h1/reference.json','carespace/sensors.py']
    return dict(baseline=PARENT,baseline_files=sha(HERE/'base7.json'),care_commit=c['care_commit'],
           care={f:sha(care/f) for f in names if (care/f).is_file()},seed=c['seed'],render=cfg['render'],
           bed_and_manikin=digest(*(x for part in model.static for x in part)),
           h1_visual=digest(*(x for _,v,g in model.rig.links for x in [v,*g])),
           link_order=model.links,h1_colors=model.rig.colors,blanket_faces=digest(model.room.faces),uv=digest(model.room.uv),
           config=c,mesh=read(src/'initial.json'),
           generator={n:sha(HERE/n) for n in ['optics7.py','project7.cc','camera7.py','capture7.py',
                      'timeline7.py','streams7.py','geometry7.py','appearance7.py']},
           ffmpeg=subprocess.check_output([ffmpeg(),'-version'],text=True).splitlines()[0])


def acquire(task):
    o,out,key,cfg,mode,ticks,reserve,stop = task
    p = o/key
    info = read(p/'record.json')
    assert read(p/'condition.json')['scene']['split']!='reserve_M9'
    dest = location(out,cfg['version'],mode,key,ticks)
    finish = dest/'capture_complete.json'
    start = now()
    t0 = time.perf_counter()
    if finish.is_file():
        proof = read(finish)
        assert cfg==read(dest/'calibration/cameras.json')
        assert proof['original']==info['source'] and proof['files']==files(dest)
        print('CACHED',dest,flush=True)
        return proof['frames']
    if stop and stop.is_file():
        print('PAUSED',key,flush=True)
        return 0
    if dest.exists():
        raise FileExistsError(f'Preserve incomplete archive before retry: {dest}')
    # The subtree for a group may be on a different storage volume.
    dest.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(dest.parent).free<reserve*2**30:
        raise OSError(f'Storage guard reached for {out}')
    streams,t,controls = schedule(cfg,mode,info['first'],info['last'],ticks)
    print('EXPOSURE',start,mode,key,len(t),flush=True)
    dest.mkdir(exist_ok=False,parents=True)
    obs,cal,lab = (dest/n for n in ['observations','calibration','labels'])
    for s in obs,cal,lab:
        s.mkdir()
    ref = dict(path=str(p),episode=key,original=info['source'],condition=read(p/'condition.json'),
               source_files=sources(p,mode=='native'),pose_source='motion.npz 120 Hz, fixed head/neck',
               cloth='frames.npz[q] at control times, raw.npz[q] or q120.zst at other times. See state.csv.')
    dump(lab/'source.json',ref)
    m,q = labels(p,lab,t)
    model = Render(p,cfg,m)
    summary = timeline(dest,streams,t,controls,cfg['clock_hz'])
    dump(cal/'cameras.json',cfg)
    dump(cal/'raster.json',{k:l.record for k,l in model.eyes.items()})
    dump(cal/'scene.json',material(cfg,p,model))
    np.savez_compressed(cal/'poses.npz',tick=t,**model.cal)
    writers = {}
    active = [set() for _ in t]
    for k,s in streams.items():
        dev,kind = k.rsplit('_',1)
        op = cfg['devices'][dev][kind]
        for idx in s['state']:
            active[idx].add(k)
        cls,ext = (RGBWriter,'.mp4') if kind=='rgb' else (DepthWriter,'.zst')
        writers[k] = cls(obs/(k+ext),(op['height'],op['width']),s['fps'],cfg['render'])
    init = time.perf_counter()-t0
    render = write = 0.
    for i,tick in enumerate(t):
        a = time.perf_counter()
        buffer = model.frame(i,tick,q[i],active[i])
        b = time.perf_counter()
        render += b-a
        for k,(z,_) in buffer.items():
            writers[k].write(z)
        write += time.perf_counter()-b
        if i and i%120==0:
            print('FRAME',key,i,len(t),round(render,2),round(write,2),flush=True)
    a = time.perf_counter()
    for k,writer in writers.items():
        result = writer.finish()
        assert result['decoded']==summary[k]['expected']==result['frames']
        summary[k].update(result,bytes=writer.path.stat().st_size,file=str(writer.path.relative_to(dest)))
    check = time.perf_counter()-a
    hashes = files(dest)
    size = sum((dest/k).stat().st_size for k in hashes)
    wall = time.perf_counter()-t0
    meta = dict(utc=start,finished=now(),mode=mode,version=cfg['version'],episode=key,
        scene=ref['condition']['scene'],group=ref['condition']['group'],original=info['source'],
        streams=summary,frames=len(t),first=int(t[0]),last=int(t[-1]),ticks=ticks,
        size_before_receipt=size,seconds=dict(initialize=init,render=render,encode_write=write,
        flush_decode_check=check,wall=wall),files=hashes)
    dump(finish,meta)
    print('CAPTURED',now(),mode,key,len(t),size,round(wall,2),flush=True)
    return len(t)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--source',type=Path)
    a.add_argument('--out',type=Path)
    a.add_argument('--episodes',nargs='+',required=True,help='e.g. teacher/tr00, teacher, formal, all')
    a.add_argument('--config',type=Path,default=CONFIG)
    a.add_argument('--calibration',nargs='+',type=Path,default=[])
    a.add_argument('--mode',choices=['control','native'],default='control')
    a.add_argument('--ticks',nargs=2,type=int,help='inclusive time span in physics ticks')
    a.add_argument('--workers',type=int,default=1)
    a.add_argument('--reserve-gib',type=float,default=2.)
    a.add_argument('--stop-file',type=Path)
    z = a.parse_args()
    o = z.source.resolve() if z.source else root()
    cfg = settings(z.config,z.calibration)
    out = z.out.resolve() if z.out else archive(o)
    out.mkdir(parents=True,exist_ok=True)
    allkeys = list(episodes(o))
    cases = []
    for name in z.episodes:
        found = [n for n in allkeys if name=='all' or n==name or n.startswith(name.rstrip('/')+'/')]
        if not found:
            raise KeyError(name)
        cases.extend(found)
    jobs = [(o,out,k,cfg,z.mode,z.ticks,z.reserve_gib,z.stop_file) for k in dict.fromkeys(cases)]
    print('START_CAPTURE',now(),out,cfg['version'],len(jobs),z.workers,flush=True)
    if z.workers==1:
        result = list(map(acquire,jobs))
    else:
        with ProcessPoolExecutor(z.workers) as pool:
            result = list(pool.map(acquire,jobs,chunksize=1))
    print('TOTAL_FRAMES',now(),sum(result),'completed',sum(int(n>0) for n in result),flush=True)


if __name__=='__main__':
    main()
