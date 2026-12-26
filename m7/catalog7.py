"""Audit every camera episode, including unsuccessful endings, and produce a portable file manifest."""
from pathlib import Path
import argparse,json,csv
from collections import defaultdict,Counter
import numpy as np
from common7 import table,read,load,sha,digest,spec,dump,root,HERE
from capture7 import episodes,archive,files
from sample7 import Sample,directory
from exercise7 import TRIAL,SERIES
from timeline7 import schedule
from clock7 import unpack
from lock7 import now


def check_kinematics(s,source):
    """Rebuild poses from the original, non-batched M5 robot chain."""
    from motion import Kinematics
    kin = Kinematics(source)
    cfg = s.cfg
    m = s.state
    p = s.pose
    for joint in ('Head_joint','Neck_joint'):
        np.testing.assert_array_equal(p[joint],np.full(len(m['j']),kin.r.home[joint]))
    base,head,tip = [],[],[]
    for j,g in zip(m['j'],m['gap']):
        links = kin.poses(j,g)
        base.append(links['base_link'])
        head.append(links['Head_link'])
        tip.append(links[kin.r.flange]@kin.r.tool)
    head = np.stack(head)
    a,b = cfg['devices']['kinect_top'],cfg['devices']['orbbec_head']
    tr = np.asarray(a['mount']['T_parent_rgb'])
    hr = head@b['mount']['T_parent_rgb']
    def err(name,ref):
        return float(np.max(np.abs(p[name]-ref)))
    result = dict(base_fk_max=err('T_bed_base',base),head_fk_max=err('T_bed_Head_link',head),
        tool_fk_max=float(np.max(np.abs(m['tip']-np.stack(tip)))),
        top_rgb_max=err('kinect_top_rgb_T_bed_optical',tr),
        top_depth_max=err('kinect_top_depth_T_bed_optical',tr@a['stereo']['T_rgb_depth']),
        head_rgb_max=err('orbbec_head_rgb_T_bed_optical',hr),
        head_depth_max=err('orbbec_head_depth_T_bed_optical',hr@b['stereo']['T_rgb_depth']))
    assert all(v<1.e-10 for v in result.values()),(s.path,result)
    return result


def check_labels(s,src):
    """Compare saved inference/teaching rows by source tick, including rejected actions."""
    fields = {}
    m = s.state
    ticks = m['tick']
    for f,prefix,keys in [('network.npz','network',('action','issued')),
                          ('labels.npz','correction',('label','valid','why'))]:
        file = src/f
        n = 0
        valid = 0
        if not file.is_file():
            assert prefix+'_row' not in m
        else:
            z = load(file)
            assert len(np.unique(z['tick']))==len(z['tick'])
            common,i,j = np.intersect1d(ticks,z['tick'],return_indices=True)
            match = np.full(len(ticks),-1,dtype=int)
            match[i] = j
            np.testing.assert_array_equal(match,m[prefix+'_row'])
            for k in keys:
                a = m[prefix+'_'+k]
                np.testing.assert_array_equal(a[i],z[k][j])
                if a.dtype.kind=='f':
                    assert np.isnan(a[match==-1]).all()
            if s.info['mode']=='control':
                assert len(common)==len(z['tick'])
            n = len(common)
            if prefix=='network':
                valid = int(m['has_next'][i].sum())
            else:
                valid = int(z['valid'][j].sum())
        fields[prefix+'_rows'] = n
        fields['with_next' if prefix=='network' else 'valid_correction'] = valid
    if s.info['episode'].startswith('formal/'):
        assert fields['correction_rows']==0
    return fields


def trajectory(s,src):
    # Reconcile all retained physics ticks with the complete control view;
    # q120 holds positions, motion includes every joint and gripper sample.
    r = read(src/'record.json')
    if (src/'raw.npz').is_file():
        state = 'raw.npz'
        assert sha(src/state)==r['source']
        with np.load(src/state) as f:
            q = f['q']
            np.testing.assert_array_equal(f['tick'],np.arange(1440,r['last']+1))
        method = 'raw'
    else:
        state = 'q120.zst'
        rec = read(src/'q120.json')
        assert rec['file_sha256']==sha(src/state)
        q = unpack(src/state)
        assert rec['raw_sha256']==digest(q)
        method = rec['source']
    assert q.shape==(r['last']-1439,1891,3) and np.isfinite(q).all()
    ticks = s.index['tick']
    d = ticks-1440
    m = load(src/'motion.npz')
    np.testing.assert_array_equal(m['tick'],np.arange(r['first'],r['last']+1))
    for k in m:
        np.testing.assert_array_equal(s.state[k],m[k][d])
    np.testing.assert_array_equal(s.state['cloth_sha256'],[digest(row) for row in q[d]])
    with np.load(src/'frames.npz') as f:
        np.testing.assert_array_equal(q[::5],f['q'])
        np.testing.assert_array_equal(f['tick'],m['tick'][::5])
    v = (ticks%5==0)&(ticks+5<=r['last'])
    np.testing.assert_array_equal(v,s.state['has_next'])
    np.testing.assert_array_equal(s.state['command'][v],m['goal'][d[v]+5])
    np.testing.assert_array_equal(s.state['reached'][v],m['tip'][d[v]+5])
    assert np.isnan(s.state['command'][~v]).all()
    return dict(retention=method,physical_frames=len(q),file120=state,sha120=sha(src/state))


def validate(key,version='rig-v2',series='control',full=False):
    o = root()
    src = o/key
    p = directory(key,version=version,series=series)
    s = Sample(p,o)
    r = s.info
    assert r['episode']==key and r['scene']==spec(r['scene']['id']) and s.src['episode']==key
    assert s.src['condition']==read(src/'condition.json')
    meta = read(src/'record.json')
    assert meta['source']==s.src['original']==r['original']
    idx = s.index
    assert len(r['streams'])==4
    assert files(p)==r['files']
    for n,h in s.src['source_files'].items():
        assert h==sha(src/n),n
    assert s.cfg==read(p/'calibration/cameras.json')
    stamps,all_t,ctrl = schedule(s.cfg,r['mode'],meta['first'],meta['last'],r['ticks'])
    np.testing.assert_array_equal(idx['tick'],all_t)
    np.testing.assert_array_equal(idx['control'],ctrl)
    assert np.array_equal(s.state['tick'],all_t)
    if series=='control':
        assert r['frames']==meta['frames'] and r['first']==meta['first'] and r['last']==meta['last']
        np.testing.assert_array_equal(all_t,np.arange(1440,r['last']+1,5))
        assert len(all_t)==len(ctrl) and s.state['terminal'][-1] and not s.state['has_next'][-1]
    data = []
    tf,info = s.pose,read(p/'calibration/scene.json')
    assert info['mesh']==read(src/'initial.json')
    assert info['config']==read(src/'config.json')
    from finish_check7 import colors
    colors(p)
    for n,h in info['generator'].items():
        assert sha(HERE/n)==h,n
    np.testing.assert_allclose(tf['T_bed_base']@tf['T_base_Head_link'],tf['T_bed_Head_link'],atol=1.e-10)
    for name,stream in r['streams'].items():
        dev,kind = name.rsplit('_',1)
        mount = s.cfg['devices'][dev]['mount']
        op = s.cfg['devices'][dev][kind]
        n,expected = stream['frames'],stamps[name]
        for k,v in expected.items():
            np.testing.assert_array_equal(idx[name+'_'+k],v)
        assert n==len(expected['tick'])==stream['decoded']==stream['expected'] and not stream['missing']
        assert stream['shape']==[op['height'],op['width']]
        if series=='control':
            assert stream['max_age_s']==0 and stream['missing_at_control']==0
            np.testing.assert_array_equal(idx[name+'_tick'],all_t)
        ref = tf[dev+'_T_bed_mount']@mount['T_parent_rgb']
        if dev=='kinect_top':
            np.testing.assert_array_equal(ref,np.broadcast_to(ref[0],ref.shape))
        else:
            np.testing.assert_array_equal(tf[dev+'_T_bed_mount'],tf['T_bed_Head_link'])
        if kind=='depth':
            ref = ref@s.cfg['devices'][dev]['stereo']['T_rgb_depth']
        np.testing.assert_allclose(tf[name+'_T_bed_optical'],ref,atol=1.e-10)
        data.append(dict(episode=key,version=version,series=series,stream=name,width=op['width'],
            height=op['height'],fps=stream['fps'],frames=n,decoded=stream['decoded'],
            missing=stream['missing'],max_clock_error_s=stream['clock_error_max_s'],
            missing_at_control=stream['missing_at_control'],max_age_s=stream['max_age_s'],bytes=stream['bytes'],
            path=stream['file'],sha256=r['files'][stream['file']],
            sensor_sha256=stream.get('pre_encode_sha256',stream.get('raw_sha256'))))
    cross = check_kinematics(s,info['config'])
    fields = check_labels(s,src)
    retained = trajectory(s,src) if full else {}
    receipt = 'capture_complete.json'
    bytes_total = r['size_before_receipt']+(p/receipt).stat().st_size
    hashes = {k:dict(bytes=(p/k).stat().st_size,sha256=h) for k,h in r['files'].items()}
    hashes[receipt] = dict(bytes=(p/receipt).stat().st_size,sha256=sha(p/receipt))
    assert bytes_total==sum(x['bytes'] for x in hashes.values())
    result = read(src/'result.json')
    row = dict(episode=key,series=series,version=version,scene=r['scene']['id'],split=r['scene']['split'],
           group=r['group'],passed=int(result['passed']),first=r['first'],last=r['last'],frames=r['frames'],
           observation_images=sum(d['frames'] for d in data),bytes=bytes_total,
           start=r['utc'],end=r['finished'],**r['seconds'],receipt=sha(p/receipt),
           raw_sha256=r['original'],path=str(p),resolved=str(p.resolve()),**fields,**cross,**retained)
    return row,data,hashes


def summary(rows):
    fields = ['physical_frames','frames','observation_images','bytes','render','encode_write',
              'flush_decode_check','initialize','wall']
    result = {k:sum(r.get(k,0) for r in rows) for k in fields}
    for key in ['network_rows','correction_rows','with_next','valid_correction']:
        result[key] = sum(r[key] for r in rows)
    for k in ['base_fk_max','head_fk_max','tool_fk_max','top_rgb_max','top_depth_max',
              'head_rgb_max','head_depth_max']:
        result[k] = max(r[k] for r in rows)
    result.update(episodes=len(rows),failures=sum(1-r['passed'] for r in rows))
    return result


BATCH_SERIES = 'native-1812-1852'
BATCH_KEYS = ('teacher/tr00','teacher/tr01')


def check_batch():
    from optics7 import settings,CONFIG
    from exercise7 import verify_sample
    patches = [HERE/'config'/n for n in ('orbbec_head_sdk_example.json',
                 'orbbec_head_mount_example.json','head_focal_example.json')]
    rows = []
    for key in BATCH_KEYS:
        a,b = [verify_sample(directory(key,version=v,series=BATCH_SERIES))
               for v in ('rig-v2','head-focal-105-v2')]
        assert a.cfg==settings() and b.cfg==settings(CONFIG,patches)
        assert a.cfg['devices']['kinect_top']==b.cfg['devices']['kinect_top']
        assert a.info['original']==b.info['original']==read(root()/key/'record.json')['source']
        np.testing.assert_array_equal(a.index['tick'],np.arange(1812,1853,4))
        for name,source in a.pose.items():
            if name=='orbbec_head_rgb_K':
                source = source.copy()
                source[(0,1),(0,1)] *= 1.05
                np.testing.assert_allclose(source,b.pose[name],atol=1.e-9,rtol=0)
            else:
                np.testing.assert_array_equal(source,b.pose[name])
        for name in ['frames.csv','available.csv','index.npz','labels/state.npz','labels/state.csv',
                     'labels/source.json','calibration/scene.json']:
            assert a.info['files'][name]==b.info['files'][name]
        checks = {}
        for channel,s in a.info['streams'].items():
            field = 'pre_encode_sha256' if channel.endswith('rgb') else 'raw_sha256'
            same = channel!='orbbec_head_rgb'
            assert (s[field]==b.info['streams'][channel][field])==same
            assert (a.info['files'][s['file']]==b.info['files'][s['file']])==same
            checks[channel+'_changed'] = not same
        for v in (a,b):
            validate(key,v.cfg['version'],BATCH_SERIES,full=True)
        rows.append(dict(episode=key,series=BATCH_SERIES,frames=a.info['frames'],
               source=a.info['original'],labels=a.info['files']['labels/state.npz'],
               before=sha(a.path/'capture_complete.json'),after=sha(b.path/'capture_complete.json'),**checks))
    table(root()/'bundle/m7/evidence/cameras/batch_swap.csv',rows)
    print('BATCH_SDK_MOUNT_OK',len(rows),sum(r['frames'] for r in rows),flush=True)


def catalog():
    o = root()
    base = archive(o)
    dest = o/'bundle/m7/evidence/cameras'
    dest.mkdir(exist_ok=True,parents=True)
    keys = list(episodes(o))
    condition = {str(p.parent.relative_to(o)) for p in o.rglob('condition.json')
                 if (p.parent/'record.json').exists() and 'bundle' not in p.parts}
    assert condition==set(keys),condition^set(keys)
    assert len([v for v in keys if v.startswith('formal/')])==18
    assert len([v for v in keys if v.startswith('teacher/')])==52
    assert len([v for v in keys if v.startswith('imitation/')])>=48
    training = read(o/'dataset.json')
    freeze = read(o/'freeze.json')
    assert {f'formal/{k}/{g}' for k in freeze['keys'] for g in freeze['arms']}<=set(keys)
    for name in read(o/'training'/freeze['selected']['name']/'choice.json')['rounds']:
        assert {f'imitation/{name}/{k}' for k in training['train']}<=set(keys)
    for item in o.glob('validation/*/runs.json'):
        assert {f'validation/{item.parent.name}/{k}' for k in training['validation']}<=set(keys)
    controls,others,streams,hashes = [],[],[],{}
    groups = defaultdict(list)
    pilot = read(base/'pilot_acceptance.json')
    for key in keys:
        row,obs,h = validate(key,full=True)
        assert row['start']>=pilot['verified'] or key==TRIAL
        controls.append(row)
        groups[key.split('/')[0]].append(row)
        streams.extend(obs)
        hashes[Path(row['path']).relative_to(base).as_posix()] = h
        print('ALIGNED',key,row['frames'],row['retention'],flush=True)
    check_batch()
    for version in ['rig-v2','head-focal-105-v2']:
        for episode,series in [(TRIAL,SERIES)]+[(k,BATCH_SERIES) for k in BATCH_KEYS]:
            row,obs,h = validate(episode,version,series)
            others.append(row)
            streams.extend(obs)
            hashes[Path(row['path']).relative_to(base).as_posix()] = h
    table(dest/'episodes.csv',controls+others)
    table(dest/'streams.csv',streams)
    dump(dest/'capture_sha256.json',dict(root=str(base),files=hashes))
    dump(dest/'first_episode.json',pilot)
    z = dict(verified=now(),root=str(base),raw=str(o),control=summary(controls),
             categories={k:summary(v) for k,v in groups.items()},native=summary(others),
             combined_bytes=sum(d['bytes'] for d in controls+others),
             retention=dict(Counter(r['retention'] for r in controls)),
             missing=sum(d['missing'] for d in streams),max_clock_error_s=max(d['max_clock_error_s'] for d in streams),
             sha256=sha(dest/'capture_sha256.json'))
    dump(dest/'summary.json',z)
    dump(base/'catalog.json',z)
    for n in ['episodes.csv','streams.csv','capture_sha256.json']:
        (base/n).write_bytes((dest/n).read_bytes())
    print('CAPTURE_INVENTORY',z['control'],z['combined_bytes'],flush=True)


if __name__=='__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('--episode')
    arg.add_argument('--batch-check',action='store_true')
    arg.add_argument('--full',action='store_true')
    a = arg.parse_args()
    if a.batch_check:
        check_batch()
    elif a.episode:
        print(validate(a.episode,full=a.full)[0])
    else:
        catalog()
