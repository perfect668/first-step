"""Single full episode acceptance, 30 Hz causal indexing & a calibration swap."""
from pathlib import Path
import argparse,csv,subprocess
import numpy as np
from common7 import load,read,dump,root,sha,digest,table,HERE,teacher
from capture7 import files,episodes,archive
from sample7 import Sample,directory,save
from streams7 import rawreader
from optics7 import settings,CONFIG
from geometry7 import intrinsics
from timeline7 import schedule
from lock7 import now

TRIAL = 'teacher/tr00'
SERIES = 'native-1812-2780'


def verify_sample(p):
    info = read(p/'capture_complete.json')
    assert info['files']==files(p)
    s = Sample(p)
    assert len(info['streams'])==4
    assert len({tuple(s.index[k+'_tick']) for k in info['streams']})==1
    assert all(d['frames']==d['expected']==d['decoded']==info['frames'] and
               not d['missing'] for d in info['streams'].values())
    return s


def trial():
    o = root()
    p = directory(TRIAL)
    s = verify_sample(p)
    r = s.info
    f = load(s.source/'frames.npz')
    np.testing.assert_array_equal(s.index['tick'],f['tick'])
    assert r['frames']==759 and r['first']==1440 and r['last']==5230
    assert s.state['has_next'][:-1].all() and not s.state['has_next'][-1]
    assert s.state['terminal'][-1]
    for k,d in r['streams'].items():
        assert d['fps']==24 and d['max_age_s']==0 and d['missing_at_control']==0
        np.testing.assert_array_equal(s.index[k+'_stamp'],f['tick']/120)
    # Reading a full synchronized sample independently exercises both decoders
    # and the two RGB projections of the raw, unmodified Z grids.
    for i in [0,75,138,267,456,547,659,758]:
        tick = int(f['tick'][i])
        a,b = s.at(tick)
        for key in ('q','tip','phase','j','ids','gap'):
            np.testing.assert_array_equal(a[key],f[key][i])
        if i<758:
            np.testing.assert_array_equal(a['command'],f['goal'][i+1])
            np.testing.assert_array_equal(a['reached'],f['tip'][i+1])
        for name in s.cfg['devices']:
            full = a[name+'_depth_in_rgb_m']
            assert full.shape==a[name+'_rgb'].shape[:2] and np.isfinite(full).sum()>5000
    # Unequal rates and delays are a software test only. No extra physics.
    temp = settings()
    temp['devices']['orbbec_head']['rgb'].update(fps=15,time_offset_s=.006,latency_s=.023)
    temp['devices']['kinect_top']['depth'].update(fps=24,latency_s=.012)
    sched,t,control = schedule(temp,'native',1440,5230,(1812,2780))
    checks = {}
    for key,item in sched.items():
        assert len(item['tick'])==len(np.unique(item['tick']))
        idx = np.searchsorted(item['arrival'],control/120+1.e-12,'right')-1
        available = idx>=0
        assert np.all(item['tick'][idx[available]]<=control[available])
        checks[key] = dict(frames=len(item['tick']),no_arrival=int((~available).sum()),
                           oldest_s=float(np.max(control[available]/120-item['stamp'][idx[available]])))
    size = sum(f.stat().st_size for f in p.rglob('*') if f.is_file())
    n = r['frames']
    ts = r['seconds']
    raw = sum(d['frames']*np.prod(d['shape'])*(2 if k.endswith('_depth') else 3)
              for k,d in r['streams'].items())
    rec = dict(verified=now(),episode=TRIAL,folder=str(p),mode=r['mode'],frames=n,raw_bytes=raw,
        bytes=size,bpp_frame=size/n,wall_fps=n/ts['wall'],render_fps=n/ts['render'],seconds=ts,
        duration_s=n/24,streams=r['streams'],receipt=sha(p/'capture_complete.json'),
        synthetic_schedule_test=checks)
    out = archive(o)/'pilot_acceptance.json'
    if not out.exists():
        dump(out,rec)
    else:
        assert read(out)['receipt']==rec['receipt']
    print('TRIAL_ACCEPTED',n,size,round(size/n),round(rec['wall_fps'],3),flush=True)


def corrected():
    o = root()
    p = directory(TRIAL,series=SERIES)
    alt = directory(TRIAL,version='head-focal-105-v2',series=SERIES)
    base,new = verify_sample(p),verify_sample(alt)
    assert base.cfg==settings() and new.cfg==settings(CONFIG,[HERE/'config/head_focal_example.json'])
    assert base.info['scene']==new.info['scene']
    n = base.info['frames']
    assert n==new.info['frames']==243
    expected = np.arange(1812,2781,4)
    np.testing.assert_array_equal(base.index['tick'],expected)
    assert all(x['fps']==30 and not x['missing'] for x in base.info['streams'].values())
    assert base.info['original']==new.info['original']==read(teacher('tr00')/'record.json')['source']
    unchanged = {}
    for name in ['frames.csv','available.csv','index.npz','labels/state.npz','labels/state.csv',
                 'labels/source.json','calibration/scene.json']:
        unchanged[name] = sha(p/name)
        assert unchanged[name]==sha(alt/name),name
    for field,data in base.pose.items():
        if field=='orbbec_head_rgb_K':
            kk = data.copy()
            kk[(0,1),(0,1)] *= 1.05
            np.testing.assert_allclose(kk,new.pose[field],atol=1.e-9,rtol=0)
        else:
            np.testing.assert_array_equal(data,new.pose[field])
    # Compare the full stored bitstreams and pre-encode image/decoded Z digests.
    for key,v in base.info['streams'].items():
        name = v['file']
        other = new.info['streams'][key]
        h = 'raw_sha256' if key.endswith('_depth') else 'pre_encode_sha256'
        if key!='orbbec_head_rgb':
            assert sha(p/name)==sha(alt/name) and v[h]==other[h]
            unchanged[name] = sha(p/name)
        else:
            assert sha(p/name)!=sha(alt/name) and v[h]!=other[h]
    # Explicit decoded-pixel check for all 243 changed frames.
    v = base.info['streams']['orbbec_head_rgb']
    nb = int(np.prod(v['shape'])*3)
    readers = [subprocess.Popen(rawreader(q/v['file']),stdout=subprocess.PIPE) for q in [p,alt]]
    delta = []
    for i,t in enumerate(expected):
        a,b = [np.frombuffer(rd.stdout.read(nb),'u1') for rd in readers]
        assert a.size==b.size==nb
        delta.append(dict(frame=i,tick=int(t),changed_values=int(np.count_nonzero(a!=b)),
                          mae=float(np.abs(a.astype('i2')-b).mean())))
    for rd in readers:
        assert rd.stdout.read()==b'' and rd.wait()==0
    assert all(v['changed_values'] for v in delta)
    with np.load(teacher('tr00')/'raw.npz') as raw:
        q = raw['q'][expected-1440]
        np.testing.assert_array_equal(base.state['cloth_sha256'],np.array([digest(x) for x in q]))
        for k in ['j','tip','gap','phase','tick']:
            np.testing.assert_array_equal(base.state[k],raw[k][expected-1440])
    # Enumerate causally available images at every intervening control time.
    hist = {}
    rows = list(csv.DictReader((p/'available.csv').open()))
    assert len(rows)==len(base.index['control'])
    for row in rows:
        tick = int(row['tick'])
        ids = []
        for k in base.info['streams']:
            i = int(row[k+'_frame'])
            assert int(row[k+'_missing'])==0 and 0<=i<n and int(row[k+'_tick'])==expected[i]
            assert expected[i]<=tick<expected[i]+4
            ids.append(i)
        assert len(set(ids))==1
        age = int(tick-expected[ids[0]])
        hist[str(age)] = hist.get(str(age),0)+1
    for tick in [1815,2130,2775]:
        a,b = base.at(tick,available=True,registration=False)
        assert int(a['tick'])==tick-tick%4
        assert all(v['tick']<=tick and v['arrival_s']<=tick/120+1.e-12 for v in b['streams'].values())
    # 24 Hz and 30 Hz intersect only every 20 ticks. Native-only frames use the
    # actual 120 Hz labels above; do not interpolate or relabel the movie.
    ctrl = Sample(directory(TRIAL))
    same,ic,ib = np.intersect1d(ctrl.index['tick'],expected,return_indices=True)
    assert np.all(np.diff(same)==20)
    for field in ['cloth_sha256','tip','j','gap','has_next','command','delta','phase_next']:
        np.testing.assert_array_equal(ctrl.state[field][ic],base.state[field][ib])
    for key in ['kinect_top_depth','orbbec_head_depth']:
        for i,j in zip(ic,ib):
            np.testing.assert_array_equal(ctrl.picture(key,int(i)),base.picture(key,int(j)))
    dest = o/'bundle/m7/evidence/cameras'
    dest.mkdir(parents=True,exist_ok=True)
    table(dest/'focal.csv',delta)
    rec = dict(episode=TRIAL,source=base.info['original'],split=base.info['scene']['split'],
               before=str(p),after=str(alt),before_hash=sha(p/'capture_complete.json'),
               after_hash=sha(alt/'capture_complete.json'),unchanged=unchanged,frames=n,
               first=int(expected[0]),last=int(expected[-1]),stride=4,controls=len(rows),
               age_histogram_ticks=hist,overlap=len(same),overlap_raw_z_equal=True,all_native_labels=True,
               changed_head_rgb_frames=len(delta),mae_rgb=float(np.mean([v['mae'] for v in delta])),
               head_rgb_K=[base.pose['orbbec_head_rgb_K'],new.pose['orbbec_head_rgb_K']],
               clock_equal=True,poses_equal=True,streams=base.info['streams'])
    dump(dest/'replacement.json',rec)
    for v in ['frames.csv','available.csv']:
        (dest/('native_'+v)).write_bytes((p/v).read_bytes())
    print('REPLACED',n,len(same),hist,rec['mae_rgb'],flush=True)


if __name__=='__main__':
    a = argparse.ArgumentParser()
    a.add_argument('op',choices=['trial','replace'])
    if a.parse_args().op=='trial':
        trial()
    else:
        corrected()
