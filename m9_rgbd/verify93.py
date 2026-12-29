"""Evidence check. The default needs only Python 3.10+ standard library.
--server checks retained files, paired states and repeat scores in the H1 environment.
"""
from pathlib import Path
from collections import Counter
from itertools import combinations,product
import argparse,csv,hashlib,os,sys,json,tempfile,math
import summarize93
from summarize93 import read_csv,get,GROUPS

HERE=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Use an interpreter with assertions enabled (no -O).')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def checked(base,name,h,length=None):
    p=base/name
    assert p.resolve().is_relative_to(base.resolve()) and p.is_file(),p
    if length is not None:assert p.stat().st_size==int(length),p
    assert sha(p)==h,p

def design(base):
    freeze=get(base/'freeze.json')
    source=get(HERE/'base.json')
    assert source['commit']==freeze['baseline']['base']
    assert len(freeze['sources'])==30 and len(source['source'])==186
    for f,h in freeze['sources'].items():checked(HERE,f,h)
    for f,h in freeze['references'].items():checked(base,f,h)
    checked(base,'placements.json',freeze['placements'])
    mark=get(base/'dedup.json')
    assert mark['previous']>=198 and mark['manifest']==freeze['placements']
    assert mark['duplicate_poses']==mark['duplicate_seeds']==0
    campaign=get(base/'placements.json')
    assert campaign['rows']==freeze['records'] and campaign['groups']==list(GROUPS)
    assert freeze['protocol']['paired']==campaign['n']==20
    assert freeze['protocol']['attempts']==80 and not freeze['protocol']['disturb'] and not freeze['protocol']['mppi']
    assert freeze['settings']==get(HERE/'config.json')==get(base/'dev/guard2/run.json')['rules']
    assert len(set(r['seed'] for r in campaign['rows']))==20
    assert len({(r['x_mm'],r['y_mm'],r['yaw_deg']) for r in campaign['rows']})==20
    scenes=[r['id'] for r in campaign['rows']]
    assert scenes==['rgbd_%02d'%k for k in range(20)]
    info=get(base/'inventory.json')
    inv=read_csv(base/'inventory.csv')
    assert len(inv)==len(set(x['episode'] for x in inv))==152
    seen=set()
    for split,n,f,u in [('train',48,55681,49309),('validation',4,25634,20141),('comparison',6,10727,9185)]:
        group=[x for x in inv if x['pool']==split]
        keys=set(r['scene'] for r in group)
        assert keys.isdisjoint(seen) and len(keys)==n
        seen|=keys
        assert all(int(r['streams'])==4 for r in group)
        assert sum(int(r['frames']) for r in group)==f==info['pools'][split]['frames']
        assert sum(int(r['unique']) for r in group)==u==info['pools'][split]['unique']
        p=read_csv(base/('prior_'+split+'.csv'))
        assert [(r['episode'],r['n']) for r in p]==[(r['episode'],r['frames']) for r in group]
        if split!='train':assert max(float(r['m8_max_abs_mm']) for r in p)<.002
    align=read_csv(base/'qa/alignment.csv')
    assert len(align)==84 and len(set(r['tick'] for r in align))==21
    for r in align:
        assert r['live']==r['independent'] and int(r['mismatch'])==0
        assert abs(float(r['time_s'])-int(r['tick'])/120)<1e-9 and float(r['max_px'])<.01
        if 'depth' in r['view']:assert r['depth_diff_codes']=='0'
    stock=get(base/'dev/gpilot/stock.json')
    assert stock['matched_images']==6 and stock['counts']['motion']==376
    for g in ('G0','G3'):
        swap=get(base/('dev/gpilot/tr00_'+g+'_swap.json'))
        assert swap['estimates_equal'] and swap['decisions_match']
        assert swap['actual_sidecars']!=swap['replaced_sidecars']
        if g=='G3':assert swap['n_verified']==2
    print('Protocol and 152 upstream episode records verified',freeze['commit'])
    return scenes

def diagnostic(base):
    s=base/'summary/clips'
    x=get(s/'meta.json')
    assert x['clips']==156 and x['records']==3744
    checked(HERE,'audit_clips93.py',x['source'])
    for obj in x['archive_hashes']:
        for f,h in obj.items():checked(s,f,h)
    rec=read_csv(s/'classifications.csv')
    assert len(rec)==4*x['clips']
    for pool,n in [('train',107),('validation',37),('history',12)]:
        for mode in ('V0','VT','VH','VB'):
            part=[r for r in rec if r['pool']==pool and r['mode']==mode]
            assert len(part)==n
            assert all((not int(r['extension'])) or (len(r['prefix120'])==64 and r['verified24']) for r in part)
    matrix=read_csv(s/'matrix.csv')
    assert len(matrix)==x['matrices']
    for cell in matrix:
        sub=[r for r in rec if r['pool']==cell['pool'] and r['mode']==cell['mode']
             and cell['grasp'] in ('0',r['grasp']) and (cell['by']=='all' or r[cell['by']]==cell['value'])]
        for r in sub:r['actual']=int(r['actual']);r['group']='clip';r['old_exact']=int(r['old_exact']);r['new_exact']=int(r['new_exact'])
        mat=summarize93.confusion(sub,'clip',0,cell['rule'])
        for k,v in mat.items():
            if k not in ('group','incomplete','grasp'):assert cell[k]==str(v),(k,cell,v)
    print('Independent diagnostics verified',x['clips'],'snapshots',len(matrix),'matrix rows')

def sensitivity(base):
    """Verify paired inputs, equality to the nominal closure and all quantiles.
    No image is altered by this check and the test population stays sealed.
    """
    s=base/'summary/clips'
    orig=[r for r in read_csv(s/'geometry.csv') if r['pool']=='validation' and r['step']=='track'
          and r['version']=='used' and r['mode']=='VB']
    ref={r['key']:r for r in orig}
    assert len(ref)==len(orig)==37
    assert len({r['scene'] for r in orig})==4
    cases=('nominal','drop_tiles_25pct','head_Zext_minus2','head_Zext_plus2','optical_minus2','optical_plus2')
    detail=read_csv(s/'sensitivity_detail.csv')
    assert Counter((r['key'],r['case']) for r in detail)==Counter(product(ref,cases))
    def almost(a,b):
        assert math.isclose(float(a),float(b),rel_tol=1.e-10,abs_tol=1.e-7),(a,b)
    measures=('midpoint','height','normal','approach','height_abs','normal_abs','approach_abs','angle',
              'missing_top','missing_head')
    nominal={r['key']:r for r in detail if r['case']=='nominal'}
    for r in detail:
        same=ref[r['key']]
        for k in ('pool','scene','mode','version','grasp'):assert same[k]==r[k]
        assert r['tick']==same['frame'] and r['closure']==same['tick']
        assert int(r['closure'])-int(r['tick'])=={'1':10,'2':5}[r['grasp']]
        for k in ('height','approach','normal'):almost(r[k+'_abs'],abs(float(r[k])))
        for k in ('missing_top','missing_head'):
            orig_rate=nominal[r['key']][k]
            assert 0<=float(r[k])<=1
            if r['case']=='drop_tiles_25pct':assert float(r[k])>float(orig_rate)
            else:almost(r[k],orig_rate)
        if r['case']=='nominal':
            for k in measures[:-2]+('endpoint','tangent'):almost(r[k],same[k])
    report=read_csv(s/'sensitivity.csv')
    assert Counter((r['grasp'],r['case']) for r in report)==Counter(product(('1','2'),cases))
    for row in report:
        sub=[r for r in detail if r['case']==row['case'] and r['grasp']==row['grasp']]
        assert int(row['n'])==len(sub)=={'1':4,'2':33}[row['grasp']]
        assert int(row['scenes'])==len({r['scene'] for r in sub})
        assert int(row['fallback'])==sum(int(r['fallback']) for r in sub)
        for k in measures:
            for tail,q in (('median',.50),('p95',.95)):
                almost(row[k+'_'+tail],summarize93.qtile([float(r[k]) for r in sub],q))
    print('Sensitivity verified',len(ref),'matched validation frames,',len(report),'subgroups')

def offline(base):
    d=base/'summary/offline'
    indexes=get(d/'aggregate.json')
    assert not indexes['preview'] and indexes['frames']==92042 and indexes['episodes']==152
    checked(HERE,'offline_tables93.py',indexes['source'])
    for k,a in indexes['tables'].items():
        checked(d,k+'.csv',a['sha'])
        with (d/(k+'.csv')).open(encoding='utf-8',newline='') as f:
            assert sum(1 for _ in csv.DictReader(f))==a['rows']
    m=read_csv(d/'manifest.csv')
    assert sum(int(r['n']) for r in m)==92042
    assert sum(int(r['unique']) for r in m)==78635
    assert {int(x['idx']) for x in m}==set(range(152))
    kk=read_csv(d/'keyframes.csv')
    assert len(kk)==192
    for pool,scope,grasp,step in product(('train','validation','comparison'),('unique','all'),('1','2'),('track','close')):
        sub=[x for x in kk if (x['pool'],x['scope'],x['grasp'],x['step'])==(pool,scope,grasp,step)]
        assert len({x['n'] for x in sub})==1 and int(sub[0]['n'])>=1
        assert {(x['mode'],x['version']) for x in sub}==set(product(('V0','VT','VH','VB'),('fused','used')))
        assert all(x['axes']==('closure' if step=='track' else 'current') for x in sub)
    print('Offline contrasts verified',len(kk),'keyframe rows, 92,042 ticks')

def equal_float(a,b,eps=1.e-7):
    assert math.isclose(float(a),float(b),rel_tol=1.e-9,abs_tol=eps),(a,b)

def timing(s,rr,cc):
    stats=read_csv(s/'timing.csv')
    timings=read_csv(s/'timing_episodes.csv')
    episodes={(r['key'],r['group']):r for r in rr}
    assert len(episodes)==len(timings)==len(rr)
    metrics={}
    for r in stats:
        key=r['group'],r['unit'],r['feature']
        assert key not in metrics
        assert 0<=float(r['median'])<=float(r['p95'])+1.e-7<=float(r['max'])+1.e-6 and int(r['n'])>0
        metrics[key]=r
    for r in timings:
        a=episodes[r['key'],r['group']]
        assert int(r['obs'])==a['decision_frames'] and int(r['n_actions'])==a['network']
        assert int(r['completed_network_cycles'])<=a['network']
        equal_float(a['wall_s'],r['wall_s'])
        equal_float(a['total_sim_s'],r['simulated_s'])
        equal_float(a['sim_s'],r['sim_after_S0_s'])
    for g in (*GROUPS,'all'):
        v=[r for r in timings if g in ('all',r['group'])]
        assert len(v)==(len(rr) if g=='all' else len(rr)//4)
        for key in ('execution_s','post_s','wall_s','simulated_s','peak_MiB'):
            z=metrics[g,'episode',key]
            vals=[float(r[key]) for r in v]
            assert int(z['n'])==len(vals)
            for statistic,p in [('median',.50),('p95',.95),('max',1.)]:
                equal_float(z[statistic],summarize93.qtile(vals,p))
        total=sum(int(t['obs']) for t in v)
        for key in ('render_ms','transport_plus_rpc_ms','fusion_ms','geometry_ms','vision_ms','vision_rpc_ms'):
            assert int(metrics[g,'exposure',key]['n'])==total
        count=sum(int(t['completed_network_cycles']) for t in v)
        if count:assert int(metrics[g,'network_call','cycle_ms']['n'])==count
    probes=read_csv(s/'timing_probes.csv')
    events={(r['key'],r['grasp']):r for r in cc if r['group']=='G3' and r['probe_end'] is not None}
    assert len(probes)==len(events)==sum(int(r['probes']) for r in timings)
    for r in probes:
        x=events[r['key'],int(r['grasp'])]
        assert (r['group'],r['decision'])==('G3',x['new'])
        assert x['probe_end']==int(r['end'])==int(r['start'])+60==x['tick']+60 and float(r['sim_s'])==.5
        assert int(r['extra_commands_if_old_empty'])==(12 if x['old']=='empty' else 0)
    print('Verified timing',len(timings),'episodes,',len(probes),'probes')

def matched(s,rr,cc):
    d=s/'online'
    info=get(d/'info.json')
    checked(HERE,'online_tables93.py',info['source'])
    assert info['episodes']==len(rr) and info['closes']==len(cc)
    for k,count in info['counts'].items():
        if k=='frames':assert count==sum(r['decision_frames']*3 for r in rr)
        elif k=='probe_traces':assert len(get(d/'probe_traces.json'))==count
        elif count:assert len(read_csv(d/(k+'.csv')))==count,k
    meta=get(d/'matched.json')
    checked(HERE,'matched93.py',meta['source'])
    for k,h in meta['hashes'].items():checked(d,k,h)
    data=read_csv(d/'matched_frames.csv')
    assert len(data)==meta['frames']*4 and meta['episodes']==len(rr)
    assert meta['frames']==meta['observed']==len(rr)+sum(r['s1_reached'] for r in rr)+2*len(cc)
    targets={(r['key'],r['group'],r['grasp'],r['step']):r for r in read_csv(d/'target.csv') if r['version']=='used'}
    close={(r['key'],r['group'],str(r['grasp'])):r for r in cc}
    probes=read_csv(d/'probe_context.csv')
    assert len(probes)==len(rr)//2
    assert Counter((v['key'],v['grasp']) for v in probes)==Counter(product({v['key'] for v in rr},('1','2')))
    for v in probes:
        for g in ('G2','G3'):
            unit=close.get((v['key'],g,v['grasp']))
            assert int(v[g+'_reached'])==int(bool(unit))
            if unit:
                assert int(v[g+'_tick'])==unit['tick'] and int(v[g+'_actual'])==unit['actual']
                assert v[g+'_final']==unit['new']
                assert len(v[g+'_prefix'])==64
                if g=='G3':assert v['G3_original']==unit['old']
        both=bool(int(v['G2_reached']) and int(v['G3_reached']))
        assert bool(int(v['same_context']))==(both and all(y=='1' for x,y in v.items() if x.endswith('_equal')))
        if both:
            assert int(v['surface_equal'])==int(v['G2_prefix']==v['G3_prefix'])
            if v['grasp']=='1':assert int(v['same_context'])
            if int(v['same_context']):assert v['G3_original']==v['G2_final']
    bins={}
    scans={}
    for r in data:
        key=r['key'],r['source'],r['grasp'],r['step']
        mode=r['mode']
        row=bins.setdefault(key,{})
        assert mode not in row
        row[mode]=r
        assert int(r['executed'])==int(mode=={'G0':'V0','G1':'VT','G2':'VB','G3':'VB'}[key[1]])
        if mode in ('V0','VT'):assert not int(r['head_colour'])
        if key[2:]==('1','scan'):scans.setdefault((key[0],mode),set()).add(r['q_used'])
        if key[2:]==('2','scan'):
            ref=set(r['ref_ids'].split())
            est=set(r['estimated_ids'].split())
            assert len(est)==int(r['estimated_segments']) and len(ref)==int(r['ref_segments'])
            assert len(est|ref)==int(r['distinct_segments']) and len(est&ref)==int(r['common_segments'])
        ref=close.get(key[:3])
        if ref:
            assert int(r['axes_tick'])==ref['tick'] and list(map(int,r['edge'].split()))==ref['edge']
            if int(r['executed']):
                a=targets[key]
                assert a['tick']==r['tick']
                for k in ('midpoint','angle','approach_abs','normal_abs','height_abs'):equal_float(r[k],a[k])
        else:
            assert key[3]=='scan' and not r['edge'] and not r['axes_tick'] and not r['midpoint']
    assert len(scans)==len(rr) and all(len(x)==1 for x in scans.values())
    assert len(bins)==meta['observed']
    for group in bins.values():
        assert set(group)=={'V0','VT','VH','VB'}
        assert len({(r['image_packet'],r['q0'],r['tick'],r['edge']) for r in group.values()})==1
    for r in read_csv(d/'matched_effects.csv'):
        key=r['source'],r['grasp'],r['step']
        metric=r['metric']
        new,old=r['pair'].split('-')
        eligible=[(k[0],x) for k,x in bins.items() if k[1:]==key]
        sub=[(i,float(x[old][metric]),float(x[new][metric])) for i,x in eligible if x[old][metric]]
        assert len(eligible)==int(r['included']) and len(sub)==int(r['n']) and len(sub)>0
        for col,values in [('old',[a for i,a,b in sub]),('new',[b for i,a,b in sub])]:
            for p,prob in [('p50',.50),('p95',.95)]:equal_float(r[col+'_'+p],summarize93.qtile(values,prob))
        equal_float(r['paired_delta_p50'],summarize93.qtile([b-a for i,a,b in sub],.50))
        for label,op in [('lower',float.__lt__),('higher',float.__gt__),('tied',float.__eq__)]:
            keys=[i for i,a,b in sub if op(b,a)]
            assert len(keys)==int(r[label]) and keys==r[label+'_ids'].split()
    print('Matched frames checked',len(bins),'archived states, 4 input masks each')

def spatial(s,rr,seal):
    d=s/'online'
    meta=get(d/'onset_check.json')
    assert meta['episodes']==len(rr)
    checked(HERE,'localize93.py',meta['source'])
    assert meta['lib']==seal['lib']['intersect.so']
    for k,h in meta['hashes'].items():checked(d,k+'.csv',h)
    def read_table(k):
        data=read_csv(d/(k+'.csv')) if meta['counts'][k] else []
        assert len(data)==meta['counts'][k]
        return data
    limits=seal['body']['settling']
    stable=read_table('settling')
    index={(x['key'],x['group']):x for x in rr}
    assert Counter((x['key'],x['group'],x['stage']) for x in stable)==Counter(
        (a,b,t) for (a,b),y in index.items() for t in ('S0','S1','S2') if y[t+'_tick'] is not None)
    for x in stable:
        orig=index[x['key'],x['group']]
        t=x['stage']
        assert int(x['tick'])==orig[t+'_tick']==int(x['first_tick'])+int(limits['window'])
        assert int(x['worst_material_id'])==31*int(x['row_i'])+int(x['column_j'])
        excess=set()
        for k in ('rms_mm_s','rms_extent_mm','max_extent_mm'):
            equal_float(x['limit_'+k],limits[k])
            if float(x[k])>limits[k]:excess.add(k)
        assert int(x['stable'])==orig[t+'_stable']==int(not excess)
        assert set(x['exceeded'].split())==excess
    onsets=read_table('onsets')
    faces=read_table('onset_faces')
    def loc(r):return r['key'],r['group'],int(r['grasp'])
    assert len(set(map(loc,onsets)))==len(onsets)
    assert set(map(loc,onsets))==set(map(loc,faces))
    for pair,r in index.items():
        sub=[t for t in onsets if loc(t)[:2]==pair]
        assert min([int(t['tick']) for t in sub],default=None)==r['first_finger']
        assert sum(int(t['stage_hit_ticks']) for t in sub)==r['finger_ticks']
    for x in onsets:
        rr2=[t for t in faces if loc(t)==loc(x)]
        ff={t['face'] for t in rr2}
        inc={t['face'] for t in rr2 if t['shared_bound']}
        assert len(ff)==int(x['faces']) and len(inc)==int(x['incident_faces'])
        assert len(ff-inc)==int(x['nonincident_faces'])
        assert int(x['any_bound_shared'])==int(bool(inc))
        assert int(x['all_bound_shared'])==int(ff==inc)
        assert Counter(t['link'] for t in rr2 if int(t['recorded_first']))==Counter(x['links'].split())
        for t in rr2:
            assert t['tick']==x['tick'] and t['phase']==x['phase']
            assert t['bound']==x['held'] and t['selected']==x['target']
            tri=set(t['tri'].split())
            assert len(tri)==3 and 0<=int(t['face'])<3600
            assert tri&set(t['bound'].split())==set(t['shared_bound'].split())
            assert tri&set(t['selected'].split())==set(t['shared_selected'].split())
    print('Verified',len(onsets),'stage onsets,',len(faces),'link/triangle overlaps,',len(stable),'settling windows')

def counted(base):
    s=base/'summary'
    v=get(s/'recount.json')
    checked(HERE,'recount93.py',v['source'])
    checked(HERE,'reduce93.py',v['reduce'])
    checked(s,'recount.csv',v['details'])
    reported=get(s/'offline/aggregate.json')['tables']
    assert v['tables']=={k+'.csv':x['sha'] for k,x in reported.items()}
    rec=read_csv(s/'recount.csv')
    assert v['episodes']==len(rec)==152
    assert v['ticks']==sum(int(x['frames']) for x in rec)==92042
    assert sum(int(x['unique']) for x in rec)==78635
    assert sum(int(x['blocks']) for x in rec)==v['blocks']
    assert sum(int(x['mask_parity_frames']) for x in rec)==v['mask_check_frames']
    assets={x['idx']:x for x in read_csv(s/'offline/manifest.csv')}
    assert {x['idx'] for x in rec}==set(assets)
    for r in rec:
        k=r['idx']
        a=assets[k]
        assert all(r[tag]==a[tag] for tag in ('unique','scene','episode','pool','archive','reduction'))
        n=int(r['frames'])
        assert a['n']==r['frames'] and int(r['mask_parity_frames'])==len({0,n//2,n-1})
        assert r['all_errors_match']==r['coverage_match']=='1' and int(r['fields'])>=1
    print('Offline recomputation receipts',len(rec),'episodes,',v['blocks'],'lossless blocks')

def insertion(s,closes):
    d=s/'online'
    info=get(d/'insertion.json')
    checked(HERE,'insertion93.py',info['source'])
    for f,h in info['hashes'].items():checked(d,f,h)
    data=read_csv(d/'insertion.csv')
    assert len(data)==len(closes)==info['n']
    by={(r['key'],r['group'],r['grasp']):r for r in read_csv(d/'target.csv') if r['step']=='track' and r['version']=='used'}
    for a,c in zip(data,closes):
        k=a['key'],a['group'],a['grasp']
        assert k==(c['key'],c['group'],str(c['grasp']))
        assert int(a['tick'])==c['tick'] and a['track_tick']==by[k]['tick']
        assert list(map(int,a['edge'].split()))==c['edge']
        assert float(a['script_mm'])==(.23 if c['grasp']==1 else .40)
        for axis,field in [('z','mid_depth_mm'),('y','mid_offset_y')]:
            equal_float(a[field],sum(float(a[tag+'_'+axis]) for tag in ('command','ik','visual','movement')))
        equal_float(a['visual_z'],by[k]['approach'])
        equal_float(a['visual_y'],by[k]['normal'])
        assert int(a['span'])==c['span'] and a['actual_method']==c['actual_method']
        assert int(a['input_edge_bound'])==c['input_edge_bound']
        for column,field in [('pad_max_mm','upper_mm'),('max_normal_mm','abs_slot_mm'),('margin_mm','margin_mm')]:
            if c['span']:equal_float(a[column],c[field])
            else:assert not a[column] and c[field] is None
        if c['span']:
            equal_float(a['pad_min_mm'],c['insert_mm'])
            equal_float(a['pad_min_mm'],float(a['mid_depth_mm'])+float(a['pad_min_minus_mid_mm']))
        else:assert not a['pad_min_mm'] and not a['pad_min_minus_mid_mm']
        if c['actual']:equal_float(min(c['actual_depth_mm']),a['bound_depth_mm'])
        else:assert not a['bound_depth_mm']
    for x in read_csv(d/'insertion_groups.csv'):
        metric=x['metric']
        sub=[r for r in data if (r['grasp'],r['group'])==(x['grasp'],x['group'])]
        a=[float(r[metric]) for r in sub if r[metric]]
        assert len(a)==int(x['n'])==len(sub)-int(x['n_absent'])
        for tag,p in [('min',0),('p50',.5),('p95',.95),('max',1)]:
            if a:equal_float(x[tag],summarize93.qtile(a,p))
            else:assert x[tag]==''
            if a and tag.startswith('p'):equal_float(x['abs_'+tag],summarize93.qtile([abs(v) for v in a],p))
    print('Checked depth decomposition of',len(data),'closures')

def slots(s,closes):
    d=s/'online'
    info=get(d/'slots.json')
    checked(HERE,'slot93.py',info['source'])
    checked(d,'slots.csv',info['sha256'])
    data=read_csv(d/'slots.csv')
    assert len(data)==len(closes)==info['n'] and info['x_mm']==[-8,0,8]
    cuts=read_csv(d/'jaw_sections.csv')
    refs={(r['key'],r['group'],int(r['grasp']),float(r['x_mm'])):r for r in cuts}
    pairs=0
    for a,c in zip(data,closes):
        k=a['key'],a['group'],int(a['grasp'])
        assert k==(c['key'],c['group'],c['grasp']) and int(a['tick'])==c['tick']
        assert list(map(int,a['edge'].split()))==c['edge']
        for tag in ('measured','estimate'):
            u,v=[[float(a[f'{tag}_{j}_{axis}']) for axis in 'xyz'] for j in (0,1)]
            assert all(math.isfinite(z) for z in u+v)
            actual=tag=='measured'
            two=[]
            for name,x in zip(('minus','center','plus'),info['x_mm']):
                d0=a[f'{tag}_{name}_depth']
                y0=a[f'{tag}_{name}_y']
                if u[0]==v[0] or not min(u[0],v[0])<=x<=max(u[0],v[0]):
                    assert not d0 and not y0
                    continue
                # Weighted distances from the opposite endpoint, independent
                # of which endpoint happened to be on the negative-X side.
                def expected(i):
                    return (abs(v[0]-x)*u[i]+abs(u[0]-x)*v[i])/abs(v[0]-u[0])
                equal_float(d0,-expected(2))
                equal_float(y0,expected(1))
                if x:two.append((float(d0),float(y0)))
                if actual and c['input_edge_bound']:
                    ref=refs[(*k,x)]
                    equal_float(d0,ref['depth_mm'])
                    equal_float(y0,ref['y_mm'])
                    pairs+=1
            field='insert_mm' if actual else 'est_insert_mm'
            assert (len(two)==2)==(c[field] is not None)
            if len(two)==2:
                low,high=min(x[0] for x in two),max(x[0] for x in two)
                max_y=max(abs(x[1]) for x in two)
                equal_float(low,c[field])
                equal_float(min(low,12-high,2-max_y),c['margin_mm' if actual else 'est_margin_mm'])
                if actual:
                    equal_float(high,c['upper_mm'])
                    equal_float(max_y,c['abs_slot_mm'])
    assert pairs==3*sum(c['input_edge_bound'] for c in closes)
    print('Verified',len(data),'target and visual edge pairs with',pairs,'bound sections')

def jaw(s,closes):
    d=s/'online'
    info=get(d/'jaw.json')
    checked(HERE,'jaw93.py',info['source'])
    for f,h in info['hashes'].items():checked(d,f,h)
    length=info['flat_mm']
    assert info['normal_gap_mm']==4 and info['central_width_mm']==18 and info['window_mm']==12 and 10<length<10.1
    plots=get(d/'jaw_traces.json')
    cad=read_csv(d/'jaw_cad.csv')
    for x in (-8.,0.,8.):
        sec=[v for v in cad if float(v['x_mm'])==x]
        assert len(sec)==17 and {10.,12.,20.,30.}<={float(v['insertion_mm']) for v in sec}
        for v in sec:
            gap=float(v['gap_mm'])
            equal_float(gap,float(v['upper_y_mm'])-float(v['lower_y_mm']))
            if float(v['insertion_mm'])<length:equal_float(gap,4,1.e-4)
            else:assert gap>4
    cuts=read_csv(d/'jaw_sections.csv')
    records=read_csv(d/'jaw.csv')
    assert len(plots['cloth'])==len(records)==len(closes)==info['n']
    assert len(cuts)==3*info['edge_count']==3*sum(c['actual_method']=='linear_edge' for c in closes)
    for c,r in zip(closes,records):
        def idx(v):return v['key'],v['group'],int(v['grasp']),int(v['tick'])
        k,g,n,t=idx(c)
        graph=plots['cloth'][f'{k}-{g}-{n}']
        assert len(graph)==3 and idx(r)==idx(c) and r['method']==c['actual_method']
        assert list(map(int,r['actual_ids'].split()))==c['actual_ids']
        if c['actual']:equal_float(min(c['actual_depth_mm']),r['depth_mm'])
        else:assert not r['depth_mm']
        paths=[e for e in cuts if idx(e)==idx(c)]
        if len(c['actual_ids'])!=2:
            assert not paths and not r['flat_run_limit_mm'] and not r['projected_mm2']
            continue
        assert [float(v['x_mm']) for v in paths]==[-8.,0.,8.]
        for v,segments in zip(paths,graph):
            depth=float(v['depth_mm'])
            y=float(v['y_mm'])
            equal_float(v['run_mm'],depth+float(v['end_z_mm']))
            assert abs(y)<=2.000001 and 0<=depth<=12 and 0<=float(v['run_mm'])<=length+1.e-5
            assert min(math.hypot(u-depth,w-y) for a in segments for u,w in a)<1.e-5
            assert v['limit'] in ('flat','wall','turn','edge')
            if v['limit']=='wall':equal_float(abs(float(v['end_y_mm'])),2,1.e-5)
            if v['limit']=='flat':equal_float(v['run_mm'],length,1.e-5)
        for a,b in zip(paths[::2],c['actual_depth_mm']):equal_float(a['depth_mm'],b,1.e-5)
        equal_float(r['slope_center_deg'],paths[1]['slope_deg'])
        v=min(paths,key=lambda w:float(w['end_z_mm']))
        equal_float(r['flat_run_limit_mm'],float(r['depth_mm'])+float(v['end_z_mm']))
        assert r['limited_by']==v['limit'] and r['limiting_x_mm']==v['x_mm']
        assert 0<=float(r['projected_mm2'])<=float(r['connected_mm2'])+1.e-8 and float(r['other_mm2'])>=0
    print('Measured CAD gaps and confirmed cross sections for',len(records),'closures')

def cross(s):
    d=s/'online'
    meta=get(d/'cross.json')
    checked(HERE,'cross93.py',meta['source'])
    checked(d,'onset_check.json',meta['reference'])
    for name,h in meta['hashes'].items():checked(d,name,h)
    data=read_csv(d/'cross.csv')
    events=read_csv(d/'onsets.csv') if data else []
    faces=read_csv(d/'onset_faces.csv') if data else []
    lines=get(d/'cross_mesh.json')
    assert len(events)==meta['n']==len(data) and meta['lines']==len(lines)
    def key(v):return v['key'],v['group'],int(v['grasp']),int(v['tick'])
    def pair(v):return (*key(v),v['link'],int(v['face']))
    assert {pair(line) for line in lines}=={pair(face) for face in faces}
    assert len({(*pair(line),line['cad_index']) for line in lines})==len(lines)
    eps=meta['eps_mm']
    assert eps==1.e-5
    def sub(a,b):return [x-y for x,y in zip(a,b)]
    def dot(a,b):return sum(x*y for x,y in zip(a,b))
    def on_triangle(p,tri):
        # Reconstruct the point from barycentric coordinates in this triangle,
        # independently of cross93's oriented edge half-space test.
        a,b,c=tri
        u,v,r=sub(b,a),sub(c,a),sub(p,a)
        uu,uv,vv=dot(u,u),dot(u,v),dot(v,v)
        det=uu*vv-uv**2
        assert det>0
        x=(vv*dot(r,u)-uv*dot(r,v))/det
        y=(uu*dot(r,v)-uv*dot(r,u))/det
        assert min(x,y,1-x-y)>=-eps
        assert math.dist(r,[x*m+y*n for m,n in zip(u,v)])<eps
    lookup={pair(v):v for v in faces}
    for z in lines:
        f=lookup[pair(z)]
        assert sorted(z['element'])==list(map(int,f['tri'].split()))
        for j,a in enumerate('xyz'):
            equal_float(min(p[j] for p in z['vertices']),f[a+'_min'])
            equal_float(max(p[j] for p in z['vertices']),f[a+'_max'])
        for p in (z['a'],z['b']):
            for tri in (z['cad'],z['vertices']):on_triangle(p,tri)
    for v,r in zip(data,events):
        assert key(v)==key(r) and v['bound']==r['held']
        lines_here=[z for z in lines if key(z)==key(r)]
        assert len(lines_here)==int(v['segments'])>0
        endpoints=[z[w] for z in lines_here for w in ('a','b')]
        x,y,z=zip(*endpoints)
        floor=0 if any(a['a'][0]*a['b'][0]<=0 for a in lines_here) else min(map(abs,x))
        equal_float(v['min_abs_x_mm'],floor)
        equal_float(v['max_abs_x_mm'],max(map(abs,x)))
        equal_float(v['depth_min_mm'],-max(z))
        equal_float(v['depth_max_mm'],-min(z))
        assert int(v['all_beyond_samples'])==int(floor>8+eps)
        assert int(v['all_outside_width'])==int(floor>9+eps)
        assert int(v['any_tip_plane'])==int(min(map(abs,z))<=eps)
        assert int(v['any_inner_plane'])==int(min(abs(abs(t)-float(r['gap_mm'])/2) for t in y)<=eps)
    print('Both triangles checked at each endpoint of',len(lines),'intersections')

def inverse_check(r,b):
    # Recompute the FK residual norms from the actual stop message at its
    # logged decimal precision, independently of the replay-side diagnostic.
    stop=r['stopped']
    assert int(b['ik_terminal'])==int(stop.startswith('unreachable pose'))
    if not int(b['ik_terminal']):
        assert not b['ik_joint'] and not b['ik_xyz_error_mm']
        return
    import re
    goal,delta=[[float(z) for z in t.split()] for t in re.findall(r'\[([^\]]+)\]',stop)]
    assert len(goal)==3 and len(delta)==6
    assert int(b['ik_iterations'])==90 and 0<=int(b['ik_at_guard'])<=90
    assert b['ik_joint'] and b['ik_side'] in ('lower','upper')
    if int(b['ik_at_guard']):assert b['ik_joint'] in b['ik_clipped_joints'].split()
    assert float(b['ik_nearest_rad'])>=.001-1.e-9
    for a,x in zip('xyz',goal):equal_float(b['ik_goal_'+a],x,1.e-6)
    equal_float(b['ik_xyz_error_mm'],math.hypot(*delta[:3])*1000,1.e-4)
    equal_float(b['ik_rot_error_deg'],math.degrees(math.hypot(*delta[3:])),1.e-5)

def results(base,keys):
    s=base/'summary'
    seal=sha(base/'freeze.json')
    q=get(base/'progress.json')
    assert q['n']==80 and not q['current'] and q['seal']==seal
    summarize93.run(s,keys,True)
    full=get(s/'episodes.json')
    rcheck=read_csv(s/'reaudit.csv')
    replay=read_csv(s/'rerender.csv')
    assert len(replay)==len(rcheck)==len(full)==80
    for r,a,b in zip(full,rcheck,replay):
        assert all(t['key']==r['key'] and t['group']==r['group'] for t in (a,b))
        assert r['proof']==a['input']==b['proof']
        # reaudit.csv writes a Python boolean, episodes.json uses the integer flag.
        assert r['passed'] in (0,1) and a['passed']==str(bool(r['passed']))
        assert int(a['frames120'])==r['last_tick']-1439 and a['matched']=='True'
        assert int(a['observations'])==int(b['exposures'])==r['decision_frames']
        assert int(b['clock'])==r['last_tick'] and int(b['images'])==4*r['decision_frames']
        assert int(b['by_digest'])+int(b['native_archived'])==r['decision_frames']
        assert int(a['actions'])==int(b['actions'])==r['network']
        assert all(int(b[k])==1 for k in ('model','commands_match','observer_match','network_match'))
        assert max(float(b['max_pose_difference']),float(a['pose_max']))<2e-12
        assert sha(HERE/'reaudit93.py')==a['source'] and sha(HERE/'rerender93.py')==b['source']
        inverse_check(r,b)
        complete=base/'formal'/r['key']/r['group']/'complete.json'
        assert sha(complete)==r['proof'] and get(complete)['seal']==seal
    attempt=read_csv(s/'attempts.csv')
    assert Counter((z['id'],z['group']) for z in attempt if z['outcome']=='complete')==Counter(product(keys,GROUPS))
    assert all(z['seal']==seal and z['start']>get(base/'freeze.json')['frozen_utc'] for z in attempt)
    checks=get(s/'checks.json')
    assert checks['deep'] and checks['n']==len(checks['rows'])==120
    for k in keys:
        part=[r for r in checks['rows'] if r['key']==k]
        assert [(r['group1'],r['group2']) for r in part]==list(combinations(GROUPS,2))
        assert len({(r['top_rgb'],r['S0']) for r in part})==1
        assert all(r['matched_streams']==4*r['common_state'] and r['common_state']>=1 for r in part)
        assert part[-1]['prefix']==1 and len(part[-1]['prefix120'])==64
    cc=get(s/'closes.json')
    timing(s,full,cc)
    matched(s,full,cc)
    insertion(s,cc)
    jaw(s,cc)
    slots(s,cc)
    cross(s)
    spatial(s,full,get(base/'freeze.json'))
    print('Deep pairs, M5 checks and camera-policy replay verified',len(attempt)-80,'extra attempts')

def decode_movie(path,meta):
    """Optional complete decode; ffmpeg on PATH, or the imageio-ffmpeg binary."""
    import shutil,subprocess
    cmd=shutil.which('ffmpeg')
    if not cmd:
        import imageio_ffmpeg
        cmd=imageio_ffmpeg.get_ffmpeg_exe()
    result=subprocess.run([cmd,'-v','error','-xerror','-nostdin','-threads','2','-i',str(path),
        '-map','0:v:0','-vsync','0','-nostats','-progress','pipe:1','-f','null','-'],
        check=True,stdout=subprocess.PIPE,encoding='ascii')
    status=dict(row.split('=',1) for row in result.stdout.splitlines() if '=' in row)
    assert status['progress']=='end' and int(status['frame'])==int(meta['file']['nb_frames'])
    assert int(status['dup_frames'])==int(status['drop_frames'])==0
    return int(status['frame'])

def media(base,decode=False):
    s=base/'summary'
    rr=read_csv(s/'movies.csv')
    plates=read_csv(s/'plates.csv')
    total=[]
    seen=set()
    for ref in rr:
        fn=ref['key']
        checked(base,'media/'+fn+'.json',ref['meta'])
        checked(base,'media/'+fn+'.jpg',ref['poster'])
        v=get(base/'media'/(fn+'.json'))
        assert v['key']==fn and fn not in seen and set(v['runs'])==set(GROUPS)
        seen.add(fn)
        assert (v['tick0'],v['stride'],v['rate'],v['hold_frames'])==(1440,5,24,48)
        video=v['file']
        assert (video['codec_name'],video['width'],video['height'],video['r_frame_rate'])==('h264',1920,1080,'24/1')
        assert int(video['nb_frames'])==int(ref['n']) and int(ref['end'])==v['tick1']
        equal_float(video['duration'],int(ref['n'])/24,1.e-5)
        checked(HERE,'film93.py',v['source'])
        assert v['file']['sha256']==ref['sha256'] and v['bytes']==int(ref['bytes'])
        assert (v['tick1']-v['tick0'])//5+1+v['hold_frames']==int(ref['n'])
        if int(ref['featured']) or (base/'media'/(fn+'.mp4')).is_file():
            checked(base,'media/'+fn+'.mp4',ref['sha256'],ref['bytes'])
            if decode:total.append(decode_movie(base/'media'/(fn+'.mp4'),v))
        ends=[]
        for g,h in v['runs'].items():
            record='formal/'+fn+'/'+g+'/complete.json'
            checked(base,record,h)
            ends.append(get(base/record)['result']['last'])
        assert max(ends)==v['tick1']
    assert seen and seen.issubset({x['id'] for x in get(base/'placements.json')['rows']})
    if decode:print('Decoded',len(total),'full videos,',sum(total),'frames without drop or duplication')
    for i,r in enumerate(plates):
        folder=base/'overlays'/r['name']
        checked(HERE,'overlay93.py',r['source'])
        checked(folder,'evidence.json',r['proof'])
        checked(folder.parent,folder.name+'.png',r['png'])
        v=get(folder/'evidence.json')
        assert r['key']==v['scene'] and v['tick']==int(r['tick'])
        for f,h in v['png'].items():
            if i<2 or (folder/f).exists():checked(folder,f,h)
    print('Checked',sum(int(x['featured']) for x in rr),'featured movies and',len(plates),'overlays')

def check_retained(base):
    where=get(base/'summary/paths.json')
    assert Path(where['Z']).resolve()==base.resolve()
    for table in ('inputs','server_files'):
        page=read_csv(base/'summary'/(table+'.csv'))
        for r in page:checked(Path(where[r.get('root','Z')]),r['file'],r['sha256'],r['bytes'])
        print('Checked',len(page),table,'files, bytes',sum(int(r['bytes']) for r in page),flush=True)

def deep(base,jobs):
    from freeze93 import validate
    from paired93 import quartet
    from evaluate93 import score
    from reaudit93 import one
    from concurrent.futures import ProcessPoolExecutor
    plan=validate()
    pairs=[];episodes=[];closes=[]
    with tempfile.TemporaryDirectory(dir=base/'tmp',prefix='readonly_review_') as work:
        paths=[]
        for scene in plan['records']:
            paths_source=base/'formal'/scene['id']
            pairs.extend(quartet(base/'formal',scene,sha(base/'freeze.json'),True))
            for g in GROUPS:
                r,c=score(paths_source/g)
                episodes.append(r)
                closes.extend(c)
                # Only link input folders into isolated scratch. The M5 checker
                # writes a new receipt below work/, never replacing cached results.
                target=Path(work)/'formal'/scene['id']/g
                target.parent.mkdir(parents=True,exist_ok=True)
                target.symlink_to(paths_source/g,target_is_directory=True)
                paths.append(target)
        def equal(a,p):assert json.loads(json.dumps(a,default=lambda x:x.tolist()))==get(p),p
        assert pairs==get(base/'summary/checks.json')['rows']
        equal(episodes,base/'summary/episodes.json')
        equal(closes,base/'summary/closes.json')
        # Repeat both material-depth and CAD calculations against the original
        # closed-pose archives. Do not use saved diagram coordinates as input.
        import jaw93,insertion93,cross93,slot93
        new=Path(work)/'metrology'
        new.mkdir()
        insertion93.run(base/'formal',episodes,closes,new)
        slot93.run(base/'formal',episodes,closes,new)
        jaw93.run(base/'formal',closes,new)
        cross93.run(base/'formal',new,base/'summary/online')
        for name in ('insertion.json','jaw.json','cross.json','slots.json'):
            assert get(new/name)==get(base/'summary/online'/name)
        with ProcessPoolExecutor(jobs) as pool:
            for i,r in enumerate(pool.map(one,paths),1):
                assert r['matched']
                if i%8==0:print('M5 checked',i,flush=True)
    print('All archived pairs, M5 scores, decisions and failure lists reproduced')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,default=HERE/'evidence')
    p.add_argument('--decode',action='store_true',help='Also decode every supplied movie to the end with ffmpeg')
    p.add_argument('--server',action='store_true',help='Rehash preserved trajectories and inputs, independently recalculate scores')
    p.add_argument('--stage',choices=['design','offline','all'],default='all')
    p.add_argument('-j',type=int,default=3)
    args=p.parse_args()
    base=Path(os.environ['Z']) if args.server else args.base
    keys=design(base)
    diagnostic(base)
    sensitivity(base)
    if args.stage!='design':offline(base)
    if args.stage=='all':
        counted(base)
        results(base,keys)
        media(base,args.decode)
        if args.server:
            check_retained(base)
            deep(base,args.j)
            from recount93 import recount
            recount(args.j)
    print('PASS',args.stage)
if __name__=='__main__':main()
