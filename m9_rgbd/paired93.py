"""Independent pairing and clock checks. Verify complete crossed source prefixes."""
from pathlib import Path
from itertools import combinations
import os,sys,argparse
import numpy as np
from common9 import Z,read,load,digest,dump,sha,array_sha,table
from clock7 import unpack
from clips93 import read_images
from rig93 import TR,TD,HR,HD,CHANNELS,SCHEMA
from fuse93 import SETTINGS
from evaluate93 import GROUPS,select,score

def verify(p,record,seal=None,deep=False):
    c=read(p/'complete.json')
    assert c['seal']==seal and read(p/'result.json')==c['result']
    for f,h in c['files'].items():assert sha(p/f)==h,(p,f)
    run=read(p/'condition.json')
    assert run['scene']==record and p.parent.name==record['id'] and p.name==run['group']
    assert run['started_empty'] and not run['disturb'] and not run['refine']
    last=run['physical_tick']
    f=load(p/'frames.npz')
    mot=load(p/'motion.npz')
    est=load(p/'estimate.npz')
    cam=read(p/'camera.json')
    cap=read(p/'acquire.json')
    mode,probe=SETTINGS['group'][p.name]
    assert cam['mode']==mode and cam['schema']==SCHEMA and cam['invalid']==0 and cam['depth_unit']==.001
    assert set(cam['native'])==set(CHANNELS)
    np.testing.assert_array_equal(mot['tick'],np.arange(1440,last+1))
    np.testing.assert_array_equal(f['tick'],np.arange(1440,last+1,5))
    assert f['tick'][0]==1440 and not f['count'][0]
    for k,v in mot.items():np.testing.assert_array_equal(v[::5],f[k])
    if deep:np.testing.assert_array_equal(unpack(p/'q120.zst')[::5],f['q'])
    ob=read(p/'observer.json')
    obs=select(ob,'observation')
    log=read(p/'timing.json')
    assert all(x['mppi_ms'] is None for x in log)
    assert cap['observed']==[x['tick'] for x in obs]==est['tick'].tolist()==[x['tick'] for x in cap['render']]
    assert est['tick'][0]==1440 and (np.diff(est['tick'])>0).all()
    ids=(est['tick']-1440)//5
    for k in ('tick','j','gap','tip'):np.testing.assert_array_equal(est[k],f[k][ids])
    for s in ('S1','S2'):
        r=read(p/'states.json').get(s)
        if r:assert r['wait_ticks']==1440 and r['tick'] in f['tick']
    commands={}
    if (p/'commands.npz').exists():
        commands=load(p/'commands.npz')
        assert len(commands['tick'])==len(cap['steps'])
        for k in ('gap','j','tip'):
            np.testing.assert_array_equal(commands[k],f[k][(commands['tick']-1440)//5+1])
        assert [x[0] for x in cap['steps']]==commands['tick'].tolist()
        assert [x[1] for x in cap['steps']]==commands['phase'].tolist()
    else:assert not cap['steps']
    first=cap['render'][0]
    times={}
    for j,(sensor,e,k) in enumerate(zip(cap['render'],obs,ids)):
        t=sensor['tick']
        assert set(sensor['images'])==set(CHANNELS) and e['mode']==mode
        assert sensor['images'][TR]==est['rgb'][j]==e['rgb'] and e['crop']==est['crop'][j]
        for key in ('raw','fused','used'):assert digest(est[key][j])==e[key+'_hash']
        if mode=='V0':assert e['fused_hash']==e['raw_hash']
        for lens in (TR,TD):assert first['T'][lens]==sensor['T'][lens]
        if sensor.get('archive'):
            path=p/'images'/f'{t}.zst'
            assert sha(path)==sensor['archive']
            if deep:
                frames=read_images(path)
                assert sensor['images']=={k:array_sha(x) for k,x in frames.items()}
        times[t]=dict(images=sensor['images'],T=sensor['T'],index=j,robot=digest(f['j'][k],f['gap'][k]),
                     web=digest(f['q'][k]),prior=e['raw_hash'],fused=e['fused_hash'],used=e['used_hash'])
    if probe:
        vs=select(ob,'verified_close')
        assert len(vs)<=len(select(ob,'probe_start'))==len(select(ob,'estimated_close'))
        for check in vs:
            assert check['end']-check['start']==60 and check['steps']==12
            t=check['start']
            assert np.array_equal([q['tick'] for q in check['series']],np.arange(t+5,t+61,5))
            for tt in range(t,t+61,5):assert tt in times
    else:assert not select(ob,'probe_start') and not select(ob,'verified_close')
    return dict(times=times,first=digest(*(f[k][0] for k in ('q','v','j','gap','tip','ids'))),
        condition=run,closes=select(read(p/'events.json'),'close'),estimates=select(ob,'estimated_close'),
        commands=commands,scan=select(ob,'scan'),motion=mot,frames=f,cam=cam['native'],path=p)

def pair(a,b,full=False):
    ga,gb=a['path'].name,b['path'].name
    assert a['first']==b['first'] and a['cam']==b['cam']
    common=sorted(a['times'].keys()&b['times'].keys())
    n=nr=0
    for t in common:
        l,r=a['times'][t],b['times'][t]
        if l['robot']!=r['robot']:continue
        assert l['T']==r['T']
        nr+=1
        if l['web']!=r['web']:continue
        assert l['images']==r['images'] and l['prior']==r['prior']
        n+=1
    assert n>=1 and common[0]==1440 and a['times'][1440]['images']==b['times'][1440]['images']
    d=dict(key=a['path'].parent.name,group1=ga,group2=gb,common=len(common),robot_equal=nr,
        common_state=n,matched_streams=n*4,S0=a['first'],top_rgb=a['times'][1440]['images'][TR],
        prefix=None,close_tick=None,through_tick=None,obs_to_close=None,prefix120=None)
    if (ga,gb)==('G2','G3'):
        if a['closes']:
            assert b['closes'] and a['closes'][0]==b['closes'][0] and a['estimates'][0]==b['estimates'][0]
            d['close_tick']=end=a['closes'][0]['tick']
        else:
            assert not b['closes'] and a['condition']['physical_tick']==b['condition']['physical_tick']
            end=a['condition']['physical_tick']
        assert a['scan']==b['scan']
        for key in a['motion']:
            z=end-1440+1
            np.testing.assert_array_equal(a['motion'][key][:z],b['motion'][key][:z])
        for key in a['frames']:
            z=(end-1440)//5+1
            np.testing.assert_array_equal(a['frames'][key][:z],b['frames'][key][:z])
        z=(end-1440)//5
        for key in a['commands']:
            if not key.endswith('_ms'):
                np.testing.assert_array_equal(a['commands'][key][:z],b['commands'][key][:z])
        left,right=[{t:row for t,row in obj['times'].items() if t<=end} for obj in (a,b)]
        assert left==right
        if full:
            limit=end-1440+1
            prefix=[digest(unpack(v['path']/'q120.zst')[:limit]) for v in (a,b)]
            assert prefix[0]==prefix[1]
            d['prefix120']=prefix[0]
        d.update(prefix=1,through_tick=end,obs_to_close=len(left))
    return d

def quartet(base,s,seal=None,deep=False):
    branches={g:verify(base/s['id']/g,s,seal,deep) for g in GROUPS}
    return [pair(branches[g],branches[h],deep) for g,h in combinations(GROUPS,2)]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dev')
    p.add_argument('--deep',action='store_true')
    args=p.parse_args()
    if args.dev:
        from common7 import spec
        root=Z/'dev'/args.dev
        records=[spec('tr00')]
        dest=root/'audit'
        seal=None
    else:
        root=Z/'formal'
        records=read(Z/'placements.json')['rows']
        seal=sha(Z/'freeze.json')
        dest=Z/'summary'
    dest.mkdir(exist_ok=True,parents=True)
    data=[]
    for r in records:
        rr=quartet(root,r,seal,args.deep)
        data.extend(rr)
        print('PAIR',r['id'],rr[-1]['through_tick'],rr[-1]['obs_to_close'],flush=True)
    table(dest/'checks.csv',data)
    dump(dest/'checks.json',dict(deep=args.deep,n=len(data),rows=data))
if __name__=='__main__':main()
