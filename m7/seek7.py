"""Test frame-accurate access by comparing random reads to a full sequential decode."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess

import numpy as np

from common7 import table,sha,read
from sample7 import Sample,directory
from streams7 import rawreader,depth_block


def sequential(path,info,indices):
    frames = {}
    size = int(np.prod(info['shape']))*3
    with subprocess.Popen(rawreader(path),stdout=subprocess.PIPE) as stream:
        for i in range(info['frames']):
            b = stream.stdout.read(size)
            if len(b)!=size:
                raise ValueError(f'Short RGB frame {i} in {path}')
            if i in indices:
                frames[i] = sha256(b).hexdigest()
        assert stream.stdout.read()==b'' and stream.wait()==0
    return frames


def check(episode,archive=None,version='rig-v2',series='control'):
    path = directory(episode,archive,version,series)
    reader = Sample(path)
    rows = []
    for key,stream in sorted(reader.info['streams'].items()):
        n = stream['frames']
        if n==0:
            continue
        file = path/stream['file']
        assert sha(file)==reader.info['files'][stream['file']]
        # Include a depth-block boundary, a keyframe boundary and the final frame.
        gop = reader.cfg['render']['keyframe_interval']
        chunk = reader.cfg['render']['depth_block']
        indices = {i for i in [0,1,chunk-1,chunk,gop-1,gop,138,n//2,n-2,n-1] if 0<=i<n}
        ref = {}
        if key.endswith('_rgb'):
            ref = sequential(file,stream,indices)
        else:
            index = file.with_suffix('.json')
            assert sha(index)==reader.info['files'][index.relative_to(path).as_posix()]
            meta = read(index)
            h = sha256()
            for block in meta['blocks']:
                b = depth_block(file,block,meta['shape'])
                h.update(b)
                for i in indices:
                    if 0<=i-block['first']<len(b):
                        ref[i] = sha256(b[i-block['first']]).hexdigest()
            assert h.hexdigest()==stream['raw_sha256'] and meta['frames']==n
        assert set(ref)==indices
        for i in np.random.default_rng(7).permutation(sorted(indices)):
            j = int(i)
            a = reader.picture(key,j)
            h = sha256(a).hexdigest()
            assert h==ref[j],(path,key,j)
            rows.append(dict(episode=episode,version=version,series=series,key=key,
                       frame=j,tick=int(reader.index[key+'_tick'][j]),frames=n,sha256=h))
        print('SEEK_OK',episode,version,series,key,len(indices),n,flush=True)
    return rows


def suite():
    for ep in ('teacher/tr00','teacher/tr10','imitation/round1/tr00','formal/ab00/B',
               'formal/ab02/B','formal/ab05/C'):
        yield ep,'rig-v2','control'
    yield 'teacher/tr00','rig-v2','native-1812-2780'
    for ep in ('teacher/tr00','teacher/tr01'):
        yield ep,'head-focal-105-v2','native-1812-1852'


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    b = p.add_mutually_exclusive_group()
    b.add_argument('--suite',action='store_true',help='Check representative episodes from the M7 capture')
    b.add_argument('--episodes',nargs='+',default=['teacher/tr00'])
    p.add_argument('--archive',type=Path)
    p.add_argument('--version',default='rig-v2')
    p.add_argument('--series',default='control')
    p.add_argument('--out',type=Path)
    a = p.parse_args()
    jobs = suite() if a.suite else ((ep,a.version,a.series) for ep in a.episodes)
    rows = []
    for ep,version,series in jobs:
        rows.extend(check(ep,a.archive,version,series))
    if a.out:
        table(a.out,rows)
    print('FRAMES_VERIFIED',len(rows))
