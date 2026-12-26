"""Certify M7 display finish and compare material-only revisions on the same trajectory."""
from pathlib import Path
import argparse
from common7 import read,dump,sha,root,table,HERE
from appearance7 import category
from capture7 import archive


def colors(path):
    scene = read(path/'calibration/scene.json')
    paint = read(path/'calibration/cameras.json')['render']['h1_finish']
    expected = {n:paint[category(n)] for n in scene['link_order'] if category(n)}
    assert scene['h1_colors']==expected
    assert len(expected)==24
    for k,v in expected.items():
        if category(k)=='arm':
            assert min(v)>=225 and max(v)-min(v)<=5
        else:
            assert max(v)<=32
    return expected


def check(o,partial=False):
    parent = archive(o)
    rows = []
    samples = None
    for old,new in [('rig-v1','rig-v2'),('head-focal-105','head-focal-105-v2')]:
        if not (parent/old).is_dir():
            continue
        for marker in sorted((parent/old).rglob('capture_complete.json')):
            prior = marker.parent
            sub = prior.relative_to(parent/old)
            after = parent/new/sub
            dst = after/'capture_complete.json'
            if not dst.exists() and partial:
                continue
            p,q = read(marker),read(dst)
            for k in ['mode','group','original','frames','first','last','ticks','scene','episode']:
                assert p[k]==q[k],(sub,k)
            a,b = [read(z/'calibration/cameras.json') for z in (prior,after)]
            for c in [a,b]:
                c.pop('version')
            paint = b['render'].pop('h1_finish')
            assert a==b
            samples = colors(after)
            paths = ['labels/state.npz','labels/state.csv','labels/source.json','calibration/poses.npz',
                   'index.npz','frames.csv','available.csv']
            for name in paths:
                assert p['files'][name]==q['files'][name]==sha(prior/name)==sha(after/name),(sub,name)
            rec = dict(episode=p['episode'],mode=p['mode'],from_version=old,to_version=new,
                    raw=p['original'],frames=p['frames'],labels=q['files']['labels/state.npz'],
                    extrinsics=q['files']['calibration/poses.npz'],revised=sha(dst),previous=sha(marker))
            for key,channel in p['streams'].items():
                v = q['streams'][key]
                if key.endswith('depth'):
                    assert v['raw_sha256']==channel['raw_sha256'],(sub,key)
                    assert sha(prior/v['file'])==sha(after/v['file'])
                    rec[key+'_equal_sha256'] = v['raw_sha256']
                else:
                    rec[key+'_changed'] = int(v['pre_encode_sha256']!=channel['pre_encode_sha256'])
            rows.append(rec)
    if rows:
        assert all(r['kinect_top_rgb_changed'] and r['orbbec_head_rgb_changed'] for r in rows)
        dest = o/'bundle/m7/evidence/cameras'
        dest.mkdir(exist_ok=True,parents=True)
        table(dest/'material_check.csv',rows)
        dump(dest/'material.json',dict(appearance=paint,links=samples,matched=len(rows),
             frames=sum(r['frames']for r in rows),depth_equal=True,labels_equal=True,poses_equal=True))
        print('MATERIAL_MATCH',len(rows),sum(r['frames']for r in rows),len(samples))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    opt = p.parse_args()
    check(root(),opt.partial)
