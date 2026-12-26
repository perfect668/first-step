"""Audit a copied M5 review with Python + NumPy. No GPU, CAD or EnJade required."""
import argparse
import ast
import csv
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
BASE = REPO/'m4'/'evidence'
CASES = dict(main=0, plus20=20, minus20=-20, miss=0, short=0)
PROTECT = ('other_calf', 'right_thigh', 'left_thigh', 'trunk')
PARTS = ('right_calf', *PROTECT, 'face')
LIMIT = dict(rms_mm_s=10., rms_extent_mm=1.5, max_extent_mm=7.5)
equal = np.testing.assert_array_equal
near = np.testing.assert_allclose


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def load(p):
    with np.load(p, allow_pickle=False) as a:
        return {key:a[key] for key in a}


def sha(p):
    h = sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def hashes(root, raw):
    locked = read(root/'locked.json')
    assert locked['parent']=='e10b80a2d428dedb4e7f282c3e5daf8c85cf9a87'
    for base, manifest in [(root,read(root/'sha256.json')), (REPO,read(BASE/'inputs.json')),
                           (BASE,{'S0.npz':locked['s0_sha256'], 'assets.json':locked['m4_assets'],
                                  'inputs.json':locked['m4_inputs']})]:
        for name, digest in manifest.items():
            assert sha(base/name)==digest, name
    assert locked['inherited_files']==len(read(BASE/'inputs.json'))==25
    assert locked['care_files']==len(read(BASE/'assets.json'))==135
    for name, digest in locked['policy'].items():
        p = HERE/name
        if name in ('preflight.py','trials.sh') and (root/'provenance'/name).exists():
            p = root/'provenance'/name
        assert sha(p)==digest, p
    if raw:
        for name, digest in read(root/'raw_sha256.json').items():
            assert sha(raw/name)==digest, name


class RayGrid:
    """Rasterize triangles onto the actual irregular support of the 2 mm ray grid."""
    def __init__(self, xyz):
        self.xyz = xyz
        self.origin = xyz[:,:2].min(axis=0)
        xy = np.rint((xyz[:,:2]-self.origin)/.002).astype(int)
        near(self.origin+xy*.002, xyz[:,:2], atol=1.e-10, rtol=0)
        self.size = xy.max(axis=0)+1
        self.ids = np.full(tuple(self.size), -1, dtype=int)
        self.ids[tuple(xy.T)] = np.arange(len(xy))
        assert (self.ids>=0).sum()==len(xy)

    def gaps(self, tri):
        gap = np.full(len(self.xyz), np.inf)
        uv = (tri[:,:,:2]-self.origin)/.002
        lo = np.maximum(0, np.floor(uv.min(1)).astype(int))
        hi = np.minimum(self.size, np.ceil(uv.max(1)).astype(int)+1)
        for j in np.flatnonzero((lo<hi).all(axis=1)):
            (x,y),(r,t) = lo[j],hi[j]
            k = self.ids[x:r,y:t]
            k = k[k>=0]
            if not len(k):
                continue
            a,b,c = tri[j]
            u,v = b-a,c-a
            det = u[0]*v[1]-u[1]*v[0]
            if abs(det)<1.e-13:
                continue
            dx,dy,dz = (self.xyz[k]-a).T
            s = (dx*v[1]-dy*v[0])/det
            w = (dy*u[0]-dx*u[1])/det
            h = s*u[2]+w*v[2]-dz
            take = (s>=-1.e-9)&(w>=-1.e-9)&(s+w<=1+1.e-9)&(h>=0)
            ids = k[take]
            gap[ids] = np.minimum(gap[ids], h[take])
        return gap


def projections(m, scores, states, grids, faces, series):
    equal(m['names'], list(states))
    equal(m['tick'], [s['tick'] for s in states.values()])
    assert m['q'].shape==(len(states),1891,3)
    for j, key in enumerate(states):
        tri = m['q'][j,faces].astype(float)
        for part in PARTS:
            gap = grids[part].gaps(tri)
            mask = np.isfinite(gap)
            covered = m[part+'_covered']
            equal(mask, covered[j])
            score = scores[key][part]
            n0 = int(covered[0].sum())
            lost = int((covered[0]&~mask).sum())
            assert score['total']==len(mask) and score['covered']==mask.sum()
            assert score['lost']==lost and score['baseline_covered']==n0
            assert score['exposed']==(lost/n0 if n0 else None)
            assert score['fraction']==mask.mean()
            if part=='right_calf':
                assert score['total']==9400
                assert series['count'][m['tick'][j]-1440]==mask.sum()==states[key]['target']['covered']
                near(gap, m['right_calf_gap_m'][j], atol=2.e-12, rtol=0)
                if mask.any():
                    near(np.percentile(gap[mask]*1000,[50,95]),
                         [score['median_mm'],score['p95_mm']], atol=1.e-8, rtol=0)


def windows(folder, states, d, raw):
    w = load(folder/'windows.npz')
    for key, s in states.items():
        tick = s['tick']
        equal(w[key+'_tick'], np.arange(tick-60,tick+1))
        span = w[key+'_extent']
        assert span.shape==(1891,) and w[key+'_v2'].shape==(61,)
        values = dict(rms_mm_s=np.sqrt(w[key+'_v2'].mean()), max_mm_s=w[key+'_vmax'].max(),
                      rms_extent_mm=np.sqrt(np.mean(span**2)), max_extent_mm=span.max())
        for k,v in values.items():
            near(s['window'][k],v,rtol=1.e-6)
        assert s['stable']==all(s['window'][k]<=lim for k,lim in LIMIT.items())
        if key!='S0':
            i = tick-1440
            assert 60<=s['wait_ticks']<=1440 and s['wait_ticks']%5==0
            assert np.all(d['phase'][i-s['wait_ticks']+1:i+1]=='settle_'+key)
            assert not d['count'][i-60:i+1].any()
            if not s['stable']:
                assert s['wait_ticks']==1440
        if raw:
            if key=='S0':
                initial = load(raw['folder']/'settling0.npz')
                q,v = initial['q'], initial['v']
                equal(q[-1],raw['q'][0])
                equal(v[-1],raw['v'][0])
            else:
                q,v = raw['q'][i-60:i+1], raw['v'][i-60:i+1]
            speed = np.linalg.norm(v,axis=-1)*1000
            near(np.mean(speed**2,axis=1,dtype=np.float64),w[key+'_v2'],rtol=1.e-6)
            near(speed.max(1),w[key+'_vmax'],rtol=1.e-6)
            near(np.linalg.norm(np.ptp(q,axis=0),axis=1)*1000,span,rtol=1.e-6)


def contact(a, q, ref):
    # Reconstruct the two contact samples in the real closing frame without a target ID.
    T = np.asarray(a['T'])
    local = (q-T[:3,3])@T[:3,:3]
    candidates = []
    for name in ('near','far','head','foot'):
        edge = ref[name]
        for i,j in zip(edge[:-1],edge[1:]):
            u,v = local[i],local[j]
            if min(u[0],v[0])>-.008 or max(u[0],v[0])<.008:
                continue
            t = (np.array([-.008,.008])-u[0])/(v[0]-u[0])
            weights = np.column_stack([1-t,t])
            sample = weights@local[[i,j]]
            if (np.abs(sample)<=[.009,.002,.012]).all() and (sample[:,2]<=0).all():
                candidates.append(([i,j], weights, sample))
    if a['method']=='linear_edge':
        assert len(candidates)==1
        ids,w,p = candidates[0]
        assert ids==a['ids'] and np.linalg.matrix_rank(w)==2
        near(w, a['weights'], atol=1.e-10)
        near(p, a['samples_m'], atol=1.e-10)
    elif a['method'] in ('empty','vertex'):
        assert not candidates
        inside = (np.abs(local)<=[.009,.002,.012]).all(1)&(local[:,2]<=0)
        equal(np.flatnonzero(inside),a['ids'])
        p = local[inside]
    else:
        assert not a['ids'] and a['method'] in ('ambiguous','occluded')
        return
    if len(p):
        # Independent ray intersection along the insertion axis.
        tri = local[ref['faces']]
        for point in p:
            a0,b0,c0 = (tri-point).transpose(1,0,2)
            det = np.cross(b0-a0,c0-a0)[:,2]
            use = np.flatnonzero(abs(det)>1.e-13)
            s = np.cross(b0,c0)[use,2]/det[use]
            t = np.cross(c0,a0)[use,2]/det[use]
            u = 1-s-t
            z = s*a0[use,2]+t*b0[use,2]+u*c0[use,2]
            assert not ((s>=-1.e-8)&(t>=-1.e-8)&(u>=-1.e-8)&(z< -1.e-6)&(z>-.15)).any()


def bindings(d, events, geometry, ref, states):
    event = lambda name: [e for e in events if e['event']==name]
    closes, releases, frees = map(event, ('close','release','freed'))
    assert len(releases)==len(frees)<=len(closes)<=len(frees)+1
    expected = np.full_like(d['ids'],-1)
    tick = d['tick']
    cursor = 1
    for e in event('stage'):
        stop = e['tick']-tick[0]+1
        assert e['first']==tick[cursor] and stop>cursor
        assert (d['phase'][cursor:stop]==e['phase']).all()
        cursor = stop
    if not event('stopped'):
        assert cursor==len(tick)
    for i,a in enumerate(closes):
        start = a['tick']-tick[0]
        assert start>0 and d['gap'][start-1]>.004
        contact(a, geometry[a['tick']], ref)
        near(d['tip'][start],a['T'],atol=1.e-11)
        if i<len(releases):
            b,c = releases[i],frees[i]
            assert a['ids']==b['ids']==c['ids'] and a['local_m']==b['local_m']
            assert b['tick']==c['tick'] and b['first_open_tick']==b['tick']+1
            assert c['static_hash']==events[0]['static_hash']
            end = b['first_open_tick']-tick[0]
            near(d['tip'][end-1],b['T'],atol=1.e-11)
            if end<len(tick):
                assert d['gap'][end]>.004
        else:
            end = len(tick)
        assert end>start
        near(d['gap'][start:end],.004,atol=1.e-12)
        mat = a['ids']
        if not mat:
            continue
        expected[start:end,:len(mat)] = mat
        tcp = d['tip'][start:end]
        pts = np.asarray(a['local_m'])@tcp[:,:3,:3].transpose(0,2,1)+tcp[:,None,:3,3]
        near(d['held_xyz'][start:end,:len(mat)],pts,atol=2.e-6,rtol=0)
        equal(geometry[a['tick']][mat],a['world_m'])
        equal(geometry[a['tick']][mat],d['held_xyz'][start,:len(mat)])
        if i<len(releases):
            equal(geometry[b['tick']][mat],b['world_m'])
            equal(geometry[b['tick']][mat],d['held_xyz'][end-1,:len(mat)])
    equal(expected,d['ids'])
    equal((expected>=0).sum(axis=1),d['count'])
    if len(closes)==2:
        scan, = event('rescan')
        assert releases[0]['tick']<states['S1']['tick']==scan['tick']<closes[1]['tick']
        assert event('retarget')[-1]['tick']==closes[1]['tick']-5
        if len(releases)==2 and 'S2' in states:
            assert releases[1]['tick']<states['S2']['tick']
        row = scan['selected']
        edge = row['i']
        near(row['p'],geometry[scan['tick']][edge:edge+2].astype(float).mean(0))
    return [e['ids'] for e in closes],len(releases)


def dynamics(folder, d):
    a = read(folder/'audit.json')
    tick = d['tick']
    j,g = d['j'],d['gap']
    equal(tick,np.arange(1440,1440+len(tick)))
    assert a['first']==1440 and a['last']==tick[-1] and a['frames']==len(j)
    assert j.shape==(len(tick),11) and (len(j)-1)%5==0
    steps = np.column_stack([j,g])
    inter = np.diff(steps,axis=0).reshape(-1,5,12)
    near(inter,np.repeat(inter[:,:1],5,axis=1),atol=1.e-11,rtol=0)
    speed = abs(np.diff(j,axis=0)).max(axis=0,initial=0)*120.
    near(speed,a['peak_rad_s'])
    near(max(speed/a['limits_rad_s']),a['ratio_max'])
    near(abs(np.diff(g)).max(initial=0)*60.,a['slider_m_s'])
    assert min(a['margin_rad'])>=0 and a['ratio_max']<=1+1.e-9
    assert d['pin_error'].max()<2.e-6 and a['max_full_fk_mismatch']<1.e-9
    assert np.max(abs(d['tip']-d['goal']))<1.e-7
    near(g[0],.048)
    assert g.min()>=.004-1.e-12 and g.max()<=.048+1.e-12
    h = load(folder/'intersections.npz')
    equal(h['tick'],tick)
    assert len(h['pairs'])==a['pairs']==803 and h['first_face'].shape==(len(tick),803)
    assert bool(a['hits'])==bool(np.any(h['first_face']>=0))
    support = load(folder/'support_checks.npz')
    equal(support.pop('tick'),tick)
    inside = any(np.any(v[:,2]>0) for v in support.values())
    rep = read(folder/'support.json')
    assert inside==any(r['inside_frames'] for r in rep.values())
    near(max(0.,2-min(v[:,0].min() for v in support.values())),
         max(row['thickness_proxy_mm'] for row in rep.values()))
    deformation = load(folder/'strain.npz')
    equal(deformation['tick'], tick)
    for row in read(folder/'strain.json'):
        window = slice(row['start']-1440,row['end']-1440+1)
        near(deformation['ratio'][window].max(),row['peak_ratio'])
        near(deformation['p99'][window].max(),row['max_spatial_p99'])
    return not (a['hits'] or inside)


def probe(folder, d, closed):
    p = read(folder/'probe.json')
    t = load(folder/'probe_trace.npz')
    equal(t['tick'],d['tick'])
    equal(t['ids'],p['material_ids'])
    z = t['xyz'][:,:,2]
    start,hold = p['start']-1440, p['hold']-1440
    near((z[hold]-z[start])*1000,p['lift_mm'])
    near((z[hold]-z[-1])*1000,p['drop_mm'])
    near((d['tip'][hold,2,3]-d['tip'][start,2,3])*1000,50.,atol=.001)
    assert closed==[p['bound']]
    if folder.name=='miss':
        assert not d['count'].any() and not p['bound']
        near(abs(z[start:hold+1,0]-z[start,0]).max()*1000,p['max_absolute_edge_change_mm'])
        assert p['max_absolute_edge_change_mm']<5.
    else:
        m = len(p['bound'])
        assert m and min(p['drop_mm'][:m])>30 and max(p['lift_mm'][m:])>5.
        near(p['lift_mm'][:m],50.,atol=1.)


def one(root, name, row, raw_root, ref, grids):
    folder = root/name
    d, m, at, series = [load(folder/(f+'.npz')) for f in ('motion','masks','contacts','coverage')]
    cfg, states, ev, scores, result = [read(folder/(f+'.json')) for f in
                                       ('config','states','events','scores','result')]
    assert ev[0]['event']=='reset' and ev[0]['tick']==1440 and ev[0]['n']==1891
    assert sum(e['event']=='reset' for e in ev)==1
    assert ev[0]['shift_mm']==result['shift_mm']==CASES[name]
    expected = read(REPO/'m4/config.json')
    expected['blanket']['center'][1] += CASES[name]*.001
    assert cfg==expected and result['last']==d['tick'][-1]
    near(d['j'][0,4:],cfg['h1']['park'])
    if not CASES[name]:
        assert np.linalg.norm(m['q'][0]-ref['q'],axis=1).max()<1.e-5
    equal(series['tick'],d['tick'])
    assert int(series['total'])==9400 and series['count'].min()>=0 and series['count'].max()<=9400
    raw = None
    if raw_root:
        raw = load(raw_root/name/'raw.npz')
        raw['folder'] = raw_root/name
        for k,v in d.items():
            equal(raw[k],v)
        equal(raw['q'][at['tick']-1440],at['q'])
        equal(raw['q'][m['tick']-1440],m['q'])
        t,i = np.where(d['ids']>=0)
        equal(raw['q'][t,d['ids'][t,i]],d['held_xyz'][t,i])
    face = load(folder/'face.npz')
    equal(face['tick'],d['tick'])
    if raw:
        equal(face['x_min_m'],raw['q'][:,:,0].min(axis=1))
    equal(face['x_min_m'][at['tick']-1440],at['q'][:,:,0].min(axis=1))
    equal(face['covered'][m['tick']-1440],m['face_covered'].sum(1))
    assert (face['covered'][face['x_min_m']>cfg['face_end_x']]==0).all()
    if row:
        assert int(row['peak_face_points'])==face['covered'].max()
        near(float(row['min_x_m']),float(face['x_min_m'].min()),rtol=0,atol=1.e-12)
    geometry = dict(zip(at['tick'],at['q']))
    for k,q in zip(m['tick'],m['q']):
        equal(q,geometry[k])
    windows(folder, states, d, raw)
    projections(m,scores,states,grids,ref['faces'],series)
    closed, released = bindings(d,ev,geometry,ref,states)
    assert closed==result['closed'] and released==result['released']
    ok = dynamics(folder,d)
    ok &= all(s['stable'] for s in states.values())
    ok &= not any(s['face']['covered'] for s in scores.values())
    fractions = {key:r['right_calf']['fraction'] for key,r in scores.items()}
    ok &= fractions['S0']>=.9 and not any(e['event']=='stopped' for e in ev)
    if name in ('miss','short'):
        probe(folder,d,closed)
        ok &= len(closed)==released==1
    else:
        ok &= len(closed)==released==2 and all(closed)
        ok &= fractions.get('S1',1.)<=.2 and fractions.get('S2',0.)>=.9
        if 'S2' in states:
            near(d['j'][0],d['j'][-1],atol=1.e-11)
            assert d['gap'][-1]==d['gap'][0] and not d['count'][-1]
        losses = []
        for key in ('S0','S1','S2'):
            if key not in states:
                assert not row[key+'_pct']
                continue
            assert int(row[key+'_tick'])==states[key]['tick']
            near(float(row[key+'_pct']),100*fractions[key])
            if key!='S0':
                for part in PROTECT:
                    loss = scores[key][part]['exposed']
                    if loss is not None:
                        losses.append(loss)
                        near(float(row[key+'_'+part+'_loss_pct']),100*loss)
        if losses:
            ok &= max(losses)<=.10
            near(float(row['max_loss_pct']),100*max(losses))
        assert row['passed']==str(bool(ok))
    assert bool(ok)==result['passed']==(not result['reasons'])
    assert ok or CASES[name]!=0
    video = root/'media'/(name+'.mp4')
    if video.exists():
        info = read(video.with_suffix('.json'))
        equal(info['physics_ticks'],d['tick'][::5])
        assert int(info['nb_frames'])==len(d['tick'][::5]) and info['r_frame_rate']=='24/1'
        assert (info['width'],info['height'])==(1920,1080) and video.stat().st_size>10000
    else:
        assert CASES[name] and 'S2' not in states
    if name=='plus20' and not states['S0']['stable']:
        trace = load(root/'timeout_trace.npz')
        equal(trace['tick'],np.arange(1380,1441))
        equal(trace['xyz'][-1],m['q'][0,int(trace['material'])])
        near(np.linalg.norm(np.ptp(trace['xyz'],axis=0))*1000,states['S0']['window']['max_extent_mm'])
        assert not closed and len(d['tick'])==1
        log = root/'provenance/first_launch.log'
        if log.exists():
            last = log.read_text().strip().splitlines()[-1]
            err = ast.literal_eval(last.split('RuntimeError: ',1)[1])
            assert err==('S0 failed to settle',states['S0']['window'])
    print(name, 'PASS' if ok else 'recorded failure', len(d['tick']), 'samples,',
          closed, ', '.join(f'{k} {v:.2%}' for k,v in fractions.items()),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('review', nargs='?', type=Path, default=HERE/'evidence')
    parser.add_argument('--raw', type=Path, help='server run directory with raw.npz per trial')
    args = parser.parse_args()
    root = args.review
    if not __debug__:
        raise RuntimeError('Run without -O to enable integrity checks')
    hashes(root,args.raw)
    ref = load(BASE/'S0.npz')
    shared = load(root/'regions.npz')
    equal(ref['faces'],shared['faces'])
    assert ref['faces'].shape==(3600,3)
    grids = {key:RayGrid(shared[key+'_xyz']) for key in PARTS}
    with (root/'results.csv').open(encoding='utf-8',newline='') as f:
        summary = {row['case']:row for row in csv.DictReader(f)}
    assert list(summary)==['main','plus20','minus20']
    for name in CASES:
        one(root,name,summary.get(name),args.raw,ref,grids)
    print('Verified review integrity, geometry, motion, stability, projections and recorded outcomes.')


if __name__=='__main__':
    main()
