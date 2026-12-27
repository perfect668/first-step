"""Common contracts for the audited M7 archive. Inference does not import this."""
import os, csv, json
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from common7 import sha, digest, read, dump, table, load

BASE = Path(__file__).resolve().parent.parent
M = BASE/'m7'
E = BASE/'m8'
O = Path(os.environ['O'])
RGBD = Path(os.environ['RGBD'])
R = Path(os.environ['R'])
C = Path(os.environ['C8'])
A = R/'evidence'
TOP = 'kinect_top_rgb'
SPLITS = ('train','validation','comparison')
TRAIN = ('train','train_reserve')
SEED = 2026122708
PARENT = '7bae9a7163e25c9ba46f8d37c774695808adfa64'
DINO = R/'weights/dinov2_vits14_pretrain.pth'
DINO_SHA = 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
DINO_URL = 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth'
POLICY = M/'models/online.npz'
POLICY_SHA = 'acb66825c628ae98d3915f74966e5abf0d8043a92e7abfcd750c91a4e8627e9f'

def rows(path):
    with Path(path).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))

def captures():
    m = M/'evidence/cameras'
    raw = rows(m/'episodes.csv')
    s = [i for i in rows(m/'streams.csv') if i['stream']==TOP and i['series']=='control' and i['version']=='rig-v2']
    byname = {i['episode']:i for i in s}
    assert len(byname)==len(s)
    # Only index the 58 active scenes. Never resolve any reserved episode.
    ids = {i['id']:i['split'] for i in read(M/'split.json')['scenes'] if i['split'] in TRAIN+SPLITS[1:]}
    out = []
    for z in raw:
        if z['series']!='control' or z['version']!='rig-v2': continue
        key = z['episode']
        assert z['scene'] in ids and z['split']==ids[z['scene']]
        assert not Path(key).is_absolute() and '..' not in Path(key).parts
        assert (z['split']=='comparison') == key.startswith('formal/')
        v = byname[key]
        assert v['frames']==z['frames']==v['decoded'] and v['missing']=='0' and int(v['fps'])==24
        assert (int(v['width']),int(v['height']))==(1920,1080)
        assert v['path']=='observations/kinect_top_rgb.mp4'
        out.append(dict(episode=key,scene=z['scene'],split=z['split'],group=z['group'],
            pool='train' if z['split'] in TRAIN else z['split'],passed=int(z['passed']),
            n=int(z['frames']),stream=v['sha256'],first=int(z['first']),last=int(z['last'])))
    assert len(set(i['episode'] for i in out))==len(out)==len(s)
    out.sort(key=lambda k:(SPLITS.index(k['pool']),k['scene']!='tr00',k['scene'],not k['episode'].startswith('teacher/'),k['episode']))
    h=0
    for i,k in enumerate(out):
        k.update(idx=i,start=h)
        h+=k['n']
    return out

def camdir(key):
    return RGBD/'rig-v2'/'control'/key

def period(phase):
    if phase in ('S0','lower','approach','align','narrow','close'): return 'approach'
    if phase in ('lift_edge','clear_rim','to_knee','turn','place','let_go'):return 'uncover'
    if phase in ('clear_fold','return','withdraw','stand_by','settle_S1'):return 'settle1'
    if phase in ('reorient','reach_fold','insert','refine','reclose'):return 'regrasp'
    if phase in ('free_fold','spread','to_foot','drape','release'):return 'cover'
    if phase in ('clear_foot','park','settle_S2'):return 'settle2'
    raise KeyError(phase)

def indices(rec):
    return slice(rec['start'],rec['start']+rec['n'])

def cached(pool):
    x=read(C/'cache.json')
    assert x['roi']==sha(R/'calibration.json') and x['data']==sha(R/'dataset.npz')
    assert pool in x['ready']
    return np.load(C/'rgb.npy',mmap_mode='r')
