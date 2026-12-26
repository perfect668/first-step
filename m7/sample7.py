"""Read one synchronized RGB-D / state / action sample, or the last arrived frames."""
import argparse,json,os
from pathlib import Path
import numpy as np
from common7 import read,dump,digest,load,root,sha,HERE
from streams7 import read_rgb,DepthReader
from timeline7 import positions
from geometry7 import register,intrinsics


def directory(episode,archive=None,version='rig-v2',series='control'):
    if archive is None:
        if 'RGBD' in os.environ:
            archive = Path(os.environ['RGBD'])
        else:
            o = root()
            archive = o.parent/(o.name+'_rgbd')
    if any(Path(k).is_absolute() or '..' in Path(k).parts for k in [episode,version,series]):
        raise ValueError('Use relative episode and archive keys.')
    return Path(archive)/version/series/episode


class Sample:
    def __init__(self,p,source=None):
        self.path = p
        self.info = info = read(p/'capture_complete.json')
        self.cfg = read(p/'calibration/cameras.json')
        self.index = load(p/'index.npz')
        self.pose = load(p/'calibration/poses.npz')
        self.state = load(p/'labels/state.npz')
        self.src = read(p/'labels/source.json')
        self.hz = self.cfg['clock_hz']
        self.source = Path(self.src['path']) if source is None else source/self.src['episode']
        assert self.cfg['version']==info['version'] and info['original']==self.src['original']
        for m in (self.pose,self.state):
            np.testing.assert_array_equal(m['tick'],self.index['tick'])
        self.readers = {}

    def picture(self,key,frame):
        s = self.info['streams'][key]
        f = self.path/s['file']
        if key.endswith('_rgb'):
            return read_rgb(f,s['fps'],frame,s['shape'])
        if key not in self.readers:
            self.readers[key] = DepthReader(f)
        return self.readers[key].at(frame)

    def at(self,tick,available=False,registration=True):
        data,index,info,labels = {},self.index,self.info,{}
        meta = dict(episode=info['episode'],scene=info['scene'],group=info['group'],
                    version=info['version'],mode=info['mode'],request_tick=tick,request_s=tick/self.hz,
                    available=available,original=info['original'],streams={},labels={},registration={})
        for key in info['streams']:
            times = index[key+'_arrival'] if available else index[key+'_tick']
            i = int(np.searchsorted(times,tick/self.hz+1.e-12 if available else tick,'right')-1)
            if i<0 or (not available and times[i]!=tick):
                meta['streams'][key] = None
                continue
            j = int(index[key+'_state'][i])
            t = int(index['tick'][j])
            assert t<=tick and index[key+'_tick'][i]==t
            item = dict(frame=i,source_frame=int(index[key+'_source_frame'][i]),
                state=j,tick=t,exposure_s=float(index[key+'_stamp'][i]),arrival_s=float(index[key+'_arrival'][i]),
                age_s=tick/self.hz-float(index[key+'_stamp'][i]))
            meta['streams'][key] = item
            data[key] = self.picture(key,i)
            data[key+'_K'] = self.pose[key+'_K']
            for field in ['_T_bed_optical','_T_optical_bed']:
                data[key+field] = self.pose[key+field][j]
            labels[j] = t
        if not labels:
            raise KeyError(f'No image for tick {tick}. Inspect frames.csv or use --available.')
        indices = list(labels)
        ticks = index['tick'][indices]
        q = positions(self.source,ticks)
        for a,(j,t) in enumerate(labels.items()):
            assert digest(q[a])==self.state['cloth_sha256'][j]
            prefix = '' if len(indices)==1 else f't{t}_'
            meta['labels'][str(t)] = dict(prefix=prefix,frame=j,phase=str(self.state['phase'][j]),
                has_next=bool(self.state['has_next'][j]),phase_next=str(self.state['phase_next'][j]),
                terminal=bool(self.state['terminal'][j]),cloth_sha256=digest(q[a]))
            data[prefix+'q'] = q[a]
            for k,v in self.state.items():
                data[prefix+k] = v[j]
            for k in self.pose:
                if k in ('T_bed_base','T_base_Head_link','T_bed_Head_link','Head_joint','Neck_joint') or k.endswith('_T_bed_mount'):
                    data[prefix+k] = self.pose[k][j]
        if registration:
            for device,cfg in self.cfg['devices'].items():
                d,c = device+'_depth',device+'_rgb'
                if d in data and c in data and meta['streams'][d]['tick']==meta['streams'][c]['tick']:
                    name = device+'_depth_in_rgb_m'
                    data[name] = register(data[d],cfg)
                    meta['registration'][name] = dict(unit='m',invalid='NaN',frame=c,method='unproject raw Z, T_rgb_depth, nearest positive optical Z at rounded RGB pixel',
                        valid=int(np.isfinite(data[name]).sum()),K=intrinsics(cfg['rgb']).tolist(),
                        T_rgb_depth=cfg['stereo']['T_rgb_depth'],distortion=cfg['rgb']['distortion'])
        return data,meta


def save(reader,dest,tick,available=False,registration=True):
    images,meta = reader.at(tick,available,registration)
    dest.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(dest/'sample.npz',**images)
    dump(dest/'metadata.json',meta)
    dump(dest/'cameras.json',reader.cfg)
    return meta


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode',required=True,help='e.g. teacher/tr00 or formal/ab00/B')
    p.add_argument('--archive',type=Path)
    p.add_argument('--source',type=Path,help='optional relocated action archive root')
    p.add_argument('--version',default='rig-v2')
    p.add_argument('--series',default='control',help='e.g. native-1812-2780')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--tick',type=int)
    g.add_argument('--time',type=float,help='physics time, s')
    p.add_argument('--available',action='store_true',help='pick the last arrived observation for each stream')
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    r = Sample(directory(a.episode,a.archive,a.version,a.series),a.source)
    tick = a.tick if a.tick is not None else int(np.floor(a.time*r.hz+1.e-7) if a.available else np.rint(a.time*r.hz))
    if a.time is not None and not a.available and abs(a.time*r.hz-tick)>1.e-5:
        p.error('Use a physics timestamp or --available')
    print(json.dumps(save(r,a.out,tick,a.available),indent=2))
