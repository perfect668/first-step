"""Verify portable RGB-D evidence with NumPy. Optional --archive checks the server bytes."""
from pathlib import Path
from collections import Counter
import csv,argparse,hashlib
import numpy as np
from common7 import HERE,read,sha,load,digest,spec
from geometry7 import transform,pose,register,intrinsics,pixels
from timeline7 import schedule

eq = np.testing.assert_array_equal
near = np.testing.assert_allclose


def table(p):
    with p.open(encoding='utf8') as h:
        return list(csv.DictReader(h))


def check_sample(dest):
    p = dest/'sample'
    state = load(p/'sample.npz')
    info,cfg = [read(p/n) for n in ['metadata.json','cameras.json']]
    assert cfg==read(HERE/'config/cameras.json')
    assert info['episode']=='teacher/tr00' and info['scene']==spec('tr00')
    assert state['tick']==2130 and state['phase_next']=='to_knee' and state['has_next']
    assert state['action_end']==2135 and not state['terminal']
    eq(state['command'][:3,3]-state['tip'][:3,3],state['delta'])
    eq(state['reached'][:3,3]-state['tip'][:3,3],state['actual'])
    assert state['q'].shape==(1891,3) and state['j'].shape==(11,)
    assert info['labels']['2130']['cloth_sha256']==digest(state['q'])
    assert state['cloth_sha256']==digest(state['q'])
    near(state['T_bed_base']@state['T_base_Head_link'],state['T_bed_Head_link'],atol=1.e-10)
    for dev,d in cfg['devices'].items():
        base = state[dev+'_T_bed_mount']
        near(base,np.eye(4) if dev=='kinect_top' else state['T_bed_Head_link'],atol=1.e-10)
        T = base@pose(d['mount']['T_parent_rgb'])
        for kind in ['rgb','depth']:
            k = dev+'_'+kind
            s = info['streams'][k]
            assert s['state']==s['frame']==138 and s['tick']==2130 and s['age_s']==0
            eq(state[k+'_K'],intrinsics(d[kind]))
            ref = T if kind=='rgb' else T@pose(d['stereo']['T_rgb_depth'])
            near(state[k+'_T_bed_optical'],ref,atol=1.e-10)
            near(state[k+'_T_optical_bed']@ref,np.eye(4),atol=1.e-10)
            im = state[k]
            assert im.shape[:2]==(d[kind]['height'],d[kind]['width'])
            if kind=='depth':
                assert im.ndim==2 and im.dtype==np.uint16
                assert (im==0).any() and (im>0).any()
                ref = register(im,d)
                eq(ref,state[dev+'_depth_in_rgb_m'])
                assert np.isfinite(ref).sum()==info['registration'][dev+'_depth_in_rgb_m']['valid']
                decoded = next(v for v in table(dest/'decode.csv') if v['stream']==k and v['tick']=='2130')
                assert decoded['sha256']==hashlib.sha256(im).hexdigest()
            else:
                assert im.ndim==3 and im.shape[-1]==3 and im.dtype==np.uint8
    return info,cfg


def check_timing(dest,src,cfg):
    a = read(dest/'replacement.json')
    assert a['source']==src['original'] and a['split']=='train'
    assert a['frames']==a['changed_head_rgb_frames']==243 and a['stride']==4
    assert a['overlap_raw_z_equal'] and a['all_native_labels'] and a['clock_equal'] and a['poses_equal']
    k0,k1 = np.array(a['head_rgb_K'])
    k0[(0,1),(0,1)] *= 1.05
    near(k0,k1,rtol=0.,atol=1.e-10)
    assert len(a['unchanged'])>=10
    stats = table(dest/'focal.csv')
    assert len(stats)==243 and all(int(s['changed_values'])>0 for s in stats)
    near(np.mean([float(s['mae']) for s in stats]),a['mae_rgb'])
    streams,t,u = schedule(cfg,'native',1440,5230,[1812,2780])
    eq(t,np.arange(1812,2781,4))
    assert len(np.intersect1d(u,t))==a['overlap']==49
    index = table(dest/'native_frames.csv')
    assert len(index)==len(t)*4
    for k,v in streams.items():
        sub = [z for z in index if z['stream']==k]
        for i,(z,tick) in enumerate(zip(sub,t,strict=True)):
            assert int(z['frame'])==int(z['state'])==i
            assert int(z['tick'])==tick==int(z['source_frame'])*4
            assert float(z['timestamp_s'])==float(z['arrival_s'])==tick/120
    ages = Counter()
    for row,tick in zip(table(dest/'native_available.csv'),u,strict=True):
        assert int(row['tick'])==tick
        for name in streams:
            j = int(row[name+'_frame'])
            assert int(row[name+'_missing'])==0 and j>=0 and t[j]<=tick<t[j]+4
            assert int(row[name+'_tick'])==t[j] and int(row[name+'_source_frame'])*4==t[j]
            assert abs(float(row[name+'_age_s'])-(tick-t[j])/120)<1.e-12
        ages[str(int(tick-t[j]))]+=1
    assert dict(ages)==a['age_histogram_ticks']
    first = read(dest/'first_episode.json')
    assert first['frames']==759 and first['duration_s']==759/24
    assert all(x['decoded']==759 and not x['missing'] for x in first['streams'].values())
    return a


def check_geometry(dest):
    posecheck = read(dest/'mounts.json')
    assert posecheck['T_top_change_m']==0 and posecheck['head_FK_max_abs']<1.e-10
    assert posecheck['max_translation_m']>0 and posecheck['max_rotation_deg']>0
    for k,v in posecheck['initial_projected_px'].items():
        if k.startswith('kinect_top'):
            assert v[0][0]>v[1][0] and v[2][1]<v[0][1]
    marks = load(dest/'rays.npz')
    rows = table(dest/'visible.csv')
    groups = table(dest/'projection.csv')
    ticks = sorted({int(x['tick']) for x in rows})
    types = np.unique(marks['site'])
    assert len(ticks)==12 and len(rows)==len(ticks)*4*len(types)
    pooled = {}
    for r in rows:
        k,site,t = r['stream'],r['site'],int(r['tick'])
        sel = marks['site']==site
        get = lambda x:marks[f'{t}_{k}_{x}']
        v = sel & get('visible')
        assert np.count_nonzero(v)==int(r['visible'])
        assert not (v&~(get('line_of_sight')&get('in_fov')&get('valid_z')&get('surface'))).any()
        assert np.all(np.abs(get('near_z')[v]-get('z')[v])<=.00002)
        blocker = get('blocker')
        hidden = sel&get('in_fov')&~get('line_of_sight')
        assert int(r['by_arm'])==np.count_nonzero(hidden&np.isin(blocker,['arm','finger','wrist']))
        assert int(r['by_rail'])==np.count_nonzero(hidden&(blocker=='rail'))
        for metric,x in [('pixel_error',np.linalg.norm(get('pix')[v]-get('uv')[v],axis=1)),
                         ('cell_error_mm',np.abs(get('observed')[v]-get('cell_z')[v])*1.e3),
                         ('marker_error_mm',np.abs(get('observed')[v]-get('z')[v])*1.e3)]:
            near(x,get(metric)[v],atol=1.e-10)
            pooled.setdefault((k,site,metric),[]).extend(x)
    for g in groups:
        k,site = g['stream'],g['site']
        for metric in ['pixel_error','cell_error_mm','marker_error_mm']:
            v = pooled[k,site,metric]
            assert int(g['n'])==len(v)
            if v:
                near([float(g[metric+'_'+name]) for name in ['median','p95','max','mean']],
                     [np.median(v),np.percentile(v,95),max(v),np.mean(v)],atol=1.e-9)
        if site in ('finger','cloth','corner_patch'):
            assert int(g['n'])>0 and float(g['pixel_error_max'])<=.708
            assert float(g['cell_error_mm_p95'])<(.51 if k.endswith('depth') else .05)
    corners = table(dest/'corners.csv')
    assert len(corners)==4*len(ticks)*4
    for c in corners:
        if int(c['supported']):
            assert int(c['sight']) and int(c['in_fov'])
            assert float(c['pixel_error'])<2.2 and float(c['cell_error_mm'])<.55
    return len(ticks)


def check_finish(dest,cfg):
    finish = cfg['render']['h1_finish']
    assert finish==read(HERE/'config/cameras.json')['render']['h1_finish']
    assert min(finish['arm'])>=225 and max(finish['adapter']+finish['gripper'])<=32
    # Historic comparisons are optional on a clean rerun with only the current materials.
    if not (dest/'material.json').is_file():
        return
    m = read(dest/'material.json')
    assert m['appearance']==finish and m['labels_equal'] and m['depth_equal'] and m['poses_equal']
    links = m['links']
    for side in 'LR':
        for k in ['base']+['link'+str(i) for i in range(1,8)]:
            assert links['AR5-5_07'+side+'_'+k]==finish['arm']
        assert links[side+'_adapter']==finish['adapter']
        for k in ['base','link1','link2']:
            assert links[side+'_gripper_'+k]==finish['gripper']
    assert len(links)==24
    rows = table(dest/'material_check.csv')
    assert m['matched']==len(rows) and sum(int(r['frames']) for r in rows)==m['frames']
    for r in rows:
        assert r['kinect_top_rgb_changed']==r['orbbec_head_rgb_changed']=='1'
    if (dest/'streams.csv').is_file():
        files = read(dest/'capture_sha256.json')['files']
        streams = table(dest/'streams.csv')
        for row in rows:
            series = 'control' if row['mode']=='control' else 'native-1812-2780'
            paths = files['/'.join((row['to_version'],series,row['episode']))]
            for k,v in [('revised','capture_complete.json'),('labels','labels/state.npz'),
                        ('extrinsics','calibration/poses.npz')]:
                assert paths[v]['sha256']==row[k]
            for stream in ['kinect_top_depth','orbbec_head_depth']:
                item, = [s for s in streams if s['episode']==row['episode'] and s['series']==series
                         and s['version']==row['to_version'] and s['stream']==stream]
                assert item['sensor_sha256']==row[stream+'_equal_sha256']
    print('WHITE_ARMS_BLACK_GRIPPERS',m['matched'],m['frames'],flush=True)


def check_access(dest,streams):
    # Evidence from sequential decode vs. random access. Only the portable
    # sample is available as pixels without the server archive.
    stats = {(r['episode'],r['version'],r['series'],r['stream']):r for r in streams}
    frame = load(dest/'sample/sample.npz')
    opts = read(dest/'sample/cameras.json')['render']
    c,k = opts['depth_block'],opts['keyframe_interval']
    rows = table(dest/'readback.csv')
    seen = set()
    channels = set()
    sample = set()
    for r in rows:
        key = (r['episode'],r['version'],r['series'],r['key'])
        ch,t,j,n = r['key'],int(r['tick']),int(r['frame']),int(r['frames'])
        assert int(stats[key]['frames'])==n and 0<=j<n
        assert t==(1440+5*j if r['series']=='control' else 1812+4*j)
        assert len(bytes.fromhex(r['sha256']))==32
        assert (key,j) not in seen
        seen.add((key,j))
        channels.add(key)
        if key[:3]==('teacher/tr00','rig-v2','control') and t==2130:
            assert hashlib.sha256(frame[ch]).hexdigest()==r['sha256']
            sample.add(ch)
    from seek7 import suite
    assert len(sample)==4 and {key[:3] for key in channels}==set(suite())
    for key in channels:
        n = int(stats[key]['frames'])
        expected = {i for i in (0,1,c-1,c,k-1,k,138,n//2,n-2,n-1) if 0<=i<n}
        assert {j for name,j in seen if name==key}==expected
    assert all(len({q[3] for q in channels if q[:3]==key[:3]})==4 for key in channels)
    print('INDEXED_READBACK',len(channels),'streams',len(rows),'frames',flush=True)


def check_summaries(meta,episodes):
    """Recompute per-cohort counts, maximum pose error and time sums."""
    cat = {r['episode'].split('/')[0] for r in episodes if r['series']=='control'}
    assert cat==set(meta['categories'])
    sets = [('control',meta['control']),('native',meta['native']),*meta['categories'].items()]
    for key,reference in sets:
        if key=='control':
            group = [e for e in episodes if e['series']=='control']
        elif key=='native':
            group = [e for e in episodes if e['series']!='control']
        else:
            group = [e for e in episodes if e['series']=='control' and e['episode'].startswith(key+'/')]
        assert len(group)==reference['episodes']
        assert sum(r['passed']=='0' for r in group)==reference['failures']
        for name in ('frames','bytes','observation_images','physical_frames','network_rows',
                     'correction_rows','with_next','valid_correction'):
            assert sum(int(r.get(name) or 0) for r in group)==reference[name]
        for name in ('initialize','render','encode_write','flush_decode_check','wall'):
            near(sum(float(e[name]) for e in group),reference[name],atol=1.e-6,rtol=0)
        for name in ('base_fk_max','head_fk_max','tool_fk_max','top_rgb_max','top_depth_max',
                     'head_rgb_max','head_depth_max'):
            assert max(float(r[name]) for r in group)==reference[name]<1.e-10
    for r in episodes:
        assert 0<=int(r['with_next'])<=int(r['network_rows'])<=int(r['frames'])
        assert 0<=int(r['valid_correction'])<=int(r['correction_rows'])<=int(r['frames'])
        if not r['episode'].startswith('imitation/'):
            assert int(r['correction_rows'])==0
    print('POSE_AND_LABELS',len(episodes),'series',meta['control']['valid_correction'],'corrections',flush=True)


def inventory(dest,archive=None):
    meta = read(dest/'summary.json')
    manifest = read(dest/'capture_sha256.json')
    assert sha(dest/'capture_sha256.json')==meta['sha256'] and manifest['root']==meta['root']
    assert meta['missing']==0 and meta['max_clock_error_s']<1.e-12
    raw = read(dest.parent/'raw_sha256.json')
    files = manifest['files']
    episodes,streams = table(dest/'episodes.csv'),table(dest/'streams.csv')
    assert len(streams)==4*len(episodes)==4*len(files)
    seen = set()
    controls,frames,failures,byte_count = 0,0,0,0
    for e in episodes:
        path = '/'.join(e[k] for k in ('version','series','episode'))
        assert path not in seen
        seen.add(path)
        data = files[path]
        assert data['capture_complete.json']['sha256']==e['receipt']
        assert spec(e['scene'])['split']==e['split']!='reserve_M9'
        size = sum(int(r['bytes']) for r in data.values())
        assert size==int(e['bytes'])
        byte_count+=size
        if e['series']=='control':
            assert int(e['frames'])*5==int(e['last'])-1435 and e['first']=='1440'
            assert int(e['physical_frames'])==int(e['last'])-1439
            assert raw[e['episode']+'/'+e['file120']]==e['sha120']
            controls+=1
            frames+=int(e['frames'])
            failures+=int(e['passed']=='0')
        elif e['series']=='native-1812-2780':
            assert e['episode']=='teacher/tr00' and int(e['frames'])==243
        else:
            assert e['series']=='native-1812-1852' and e['episode'] in ('teacher/tr00','teacher/tr01')
            assert int(e['frames'])==11
        if archive:
            for name,v in data.items():
                p = archive/path/name
                assert p.stat().st_size==v['bytes'] and sha(p)==v['sha256'],str(p)
    assert seen==set(files)
    source = {k[:-len('/record.json')] for k in raw if k.endswith('/record.json') and
              k[:-len('record.json')]+'condition.json' in raw}
    recorded = {e['episode'] for e in episodes if e['series']=='control'}
    assert recorded==source,(recorded^source)
    assert controls==meta['control']['episodes']==len(recorded)
    assert frames==meta['control']['frames'] and failures==meta['control']['failures']
    assert byte_count==meta['combined_bytes']
    batches = table(dest/'batch_swap.csv')
    assert [r['episode'] for r in batches]==['teacher/tr00','teacher/tr01']
    for batch in batches:
        f = batch['series']+'/'+batch['episode']
        a,b = files['rig-v2/'+f],files['head-focal-105-v2/'+f]
        assert a['capture_complete.json']['sha256']==batch['before']
        assert b['capture_complete.json']['sha256']==batch['after']
        assert a['labels/state.npz']['sha256']==b['labels/state.npz']['sha256']==batch['labels']
        for channel in ('kinect_top_rgb','kinect_top_depth','orbbec_head_rgb','orbbec_head_depth'):
            changed = channel=='orbbec_head_rgb'
            assert (batch[channel+'_changed']=='True')==changed
            name = 'observations/'+channel+('.mp4' if channel.endswith('rgb') else '.zst')
            assert (a[name]!=b[name])==changed
    assert sum(int(v['frames']) for v in streams)==4*(frames+486+44)
    for s in streams:
        key = '/'.join(s[k] for k in ('version','series','episode'))
        assert files[key][s['path']]['sha256']==s['sha256']
        assert int(s['decoded'])==int(s['frames']) and not int(s['missing'])
        assert float(s['max_clock_error_s'])<1.e-12 and not int(s['missing_at_control'])
        if s['series']=='control':
            assert int(s['fps'])==24 and float(s['max_age_s'])==0
        else:
            assert int(s['fps'])==30 and float(s['max_age_s'])<=.02500001
    check_access(dest,streams)
    check_summaries(meta,episodes)
    return controls,frames


def verify(review,archive=None,partial=False):
    dest = review/'cameras'
    src,cfg = check_sample(dest)
    check_finish(dest,cfg)
    timing = check_timing(dest,src,cfg)
    n = check_geometry(dest)
    movie = read(dest/'keyframes/review.json')
    assert movie['source']==read(dest/'first_episode.json')['receipt']
    assert movie['frames']==759 and movie['fps']==24
    assert sha(review/'media/rgbd.mp4')==movie['sha256']
    for frame in movie['keyframes']:
        assert frame['tick']==frame['frame']*5+1440
        assert (dest/f"keyframes/frame-{frame['tick']}.jpg").is_file()
    if not partial:
        count,frames = inventory(dest,archive)
        from contact_views7 import verify as verify_closures
        verify_closures(review)
        print('RGBD_ARCHIVE',count,frames,flush=True)
    print('RGBD_CHECKS',n,'keyframes;',timing['changed_head_rgb_frames'],'changed head frames',flush=True)


if __name__=='__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--evidence',type=Path,default=HERE/'evidence')
    a.add_argument('--archive',type=Path)
    a.add_argument('--partial',action='store_true',help='before final inventory')
    args = a.parse_args()
    verify(args.evidence,args.archive,args.partial)
