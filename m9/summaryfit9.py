"""Offline M9.2 paired evidence checker. Requires NumPy, no rendering or weights."""
from pathlib import Path
from collections import Counter
from statistics import median
import hashlib,json,csv,gzip,io,argparse
import numpy as np
from stream9 import DEVS,BLOCK,BATCH,SEED,MODES,dev,draw,position,blockhash,old
from localfit9 import stripfit,stitch
from checkbranch9 import load,sha,unit,frame,jaw,equal,md
from alignmentfit9 import selection
HERE=Path(__file__).resolve().parent
SETS=('development','supplement')
LABEL=dict(development='旧开发初态',supplement='新增铺放')
STAGES=('first','S1_target','S1_safe','rescan','second','S2_target','S2_safe','passed')
ZONES=('other_calf','left_thigh','right_thigh','trunk')
def digest(s):return hashlib.sha256(s.encode('utf8')).hexdigest()
def data_csv(rows):
    f=io.StringIO()
    keys=list(dict.fromkeys(k for r in rows for k in r))
    if keys:
        w=csv.DictWriter(f,keys,lineterminator='\n')
        w.writeheader();w.writerows(rows)
    return f.getvalue()
def original_json(data):return json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n'

def validate_revision(folder):
    snap=load(folder/'snapshot.json')
    seal=load(folder/'lock.json')
    assert snap['seal']==sha(folder/'lock.json')
    assert seal['schedule']['seed']==SEED and seal['records']==dev()
    assert seal['schedule']['old_sha']==sha(HERE.parent/'m7/split.json')
    for k,h in seal['sources'].items():assert h==sha(HERE/k),k
    assert sha(folder/'validation/alignment_dev.json')==seal['checked']
    assert load(folder/'validation/selection.json')['epoch']<seal['epoch']
    for k,s in selection(folder/'validation').items():
        if k.endswith('md'):assert (folder/'validation'/k).read_bytes()==s.encode()
    old_commit=HERE/'completed_m9.json'
    if old_commit.is_file():assert load(old_commit)['seal']==seal['formal']==sha(HERE/'evidence/freeze.json')
    for name,h in seal['diagnosis'].items():
        f=HERE/'diagnosis'/name
        if f.is_file():assert sha(f)==h
    scheduled={(SETS[0],x['id']):(x,seal['epoch']) for x in dev()}
    nb=snap['batches']
    pre=load(folder/'supplement.json') if (folder/'supplement.json').is_file() else None
    if nb:
        assert pre and pre['treatment']==snap['seal'] and pre['seed']==SEED and pre['block0']==blockhash(draw(1))
        expected=draw((nb*BATCH+BLOCK-1)//BLOCK)
        assert len(expected)+len(old()['scenes'])==len({position(s) for s in expected+old()['scenes']})
        for b in range(len(expected)//BLOCK):
            entry=load(folder/'blocks'/f'block_{b:03d}.json')
            assert entry['stream']==sha(folder/'supplement.json') and entry['index']==b
            assert entry['rows']==expected[b*BLOCK:(b+1)*BLOCK]
            assert entry['hash']==blockhash(entry['rows'])
            assert entry['epoch']>=pre['epoch']>=seal['epoch']
            for n in range(b*BLOCK//BATCH,min(nb,(b+1)*BLOCK//BATCH)):
                a=load(folder/'batches'/f'batch_{n:03d}.json')
                assert a['index']==n and a['stream']==entry['stream'] and a['epoch']>=entry['epoch']
                assert a['rows']==expected[n*BATCH:(n+1)*BATCH]
                for r in a['rows']:scheduled[SETS[1],r['id']]=(r,a['epoch'])
    return snap,seal,pre,scheduled

def verify_score(r,w,receipt):
    a=w['score']
    assert a==receipt['result']
    assert r['wall_s']==receipt['wall_s'] and r['last_tick']==a['last']
    assert r['passed']==int(a['passed'])==int(not a['reasons'])
    assert r['failure']==' | '.join(' '.join(v.split()) for v in a['reasons'])
    closure=[e for e in w['held'] if e['event']=='close']
    releases=[e for e in w['held'] if e['event']=='release']
    assert a['closed']==[e['ids'] for e in closure]
    assert len(closure)==len(w['est']) and a['released']==len(releases)==r['releases']
    for b,c in zip(closure,releases):assert b['ids']==c['ids'] and b['tick']<c['tick']
    for i,tag in enumerate(['first','second']):
        if len(closure)<=i:
            assert r[tag] is None and r['est_'+tag] is None
            continue
        assert closure[i]['tick']==w['est'][i]['tick']
        assert int(bool(closure[i]['ids']))==r[tag]
        assert int(bool(w['est'][i]['ids']))==r['est_'+tag]
    assert r['first_false_pos']==int(not r['first'] and r['est_first']==1)
    assert r['first_false_neg']==int(r['first']==1 and not r['est_first'])
    assert r['rescan']==(int(w['scans'][0]['selected']) if w['scans'] else None)
    for s in ('S0','S1','S2'):
        score=w['scores'].get(s)
        if not score:
            assert all(r[s+'_'+k] is None for k in ('tick','pct','target','safe'))
            continue
        target=score['right_calf']['fraction']
        ok=target<=.2 if s=='S1' else target>=.9
        face=score['face']['covered']
        state=w['states'][s]
        assert r[s+'_tick']==state['tick'] and r[s+'_pct']==100*target and r[s+'_target']==int(ok)
        assert r[s+'_stable']==int(state['stable']) and r[s+'_face']==face
        for z in ZONES:
            loss=score[z]['exposed']
            assert r[s+'_'+z+'_pct']==(100*loss if loss is not None else None)
            if loss and loss>.10:ok=False
        assert r[s+'_safe']==int(ok and not face and state['stable'])
    if r['passed']:
        assert all(r[k] for k in STAGES) and r['releases']==2 and r['S0_safe']
        assert not r['hit_pairs'] and not r['penetration']
    a=w['network']
    assert not r['mppi'] and not r['pushed'] and r['observations']==len(w['camera'])
    assert len(a)==r['network'] and r['network_held']==sum(x['held'] for x in a)
    assert sum(x['issued'] for x in a)==r['issued']
    calls={x['tick']:x for x in w['camera']}
    assert len(calls)==len(w['camera']) and all(len(x['rgb'])==64 for x in calls.values())
    assert r['mesh_start']==calls[1440]['used'] and r['camera_start']==calls[1440]['rgb']
    assert all(e['tick'] in calls for e in a)
    for e in w['est']:assert calls[e['tick']]['context'].endswith('_measurement')
    assert len(w['targets'])==r['targets_checked']
    for t in w['targets']:
        assert calls[t['tick']]['used']==t['q']
        if t['points'] is None:
            assert stitch(t['i']) is None
            continue
        x=np.asarray(t['points'],dtype='d')
        if r['mode']=='fit':p,v,u=stripfit(x)
        else:
            p=.5*(x[2,0]+x[3,0]);v=x[3,0]-x[2,0];u=x[2,1]-x[2,0]
        normal=unit(np.cross(v,u))
        m=t['frame']
        for k,b in [('p',p),('t',unit(v)),('normal',normal),('inward',np.cross(normal,unit(v)))]:
            equal(b,m[k],atol=1.e-10)
    p=w['geometry']
    if 'closed' in p:
        assert closure[0]==p['closed']['capture'] and w['est'][0]==p['closed']['inferred']
        for label,key in [('true','actual'),('est','estimate')]:
            for k,v in jaw(p['closed'][key],np.array(p['closed']['tip'])).items():
                equal(v,r['pinch_'+label+'_'+k])
    else:assert not closure

def content(folder,snap,seal,pre,scheduled):
    rows={};files=[]
    for archive in sorted((folder/'records').glob('*.json.gz')):
        for h in json.loads(gzip.decompress(archive.read_bytes())):
            z=json.loads(h['source']);rec=json.loads(h['receipt']);executed=json.loads(h['executed'])
            r=z['row'];key=r['key'];m=r['mode'];c=r['test']
            scene,epoch=scheduled[c,key]
            assert (c,key,m) not in rows and m in MODES
            rows[c,key,m]=r
            assert r['seal']==snap['seal'] and r['group']=='C'
            assert r['receipt']==digest(h['receipt'])==z['files']['complete.json']['sha256']
            assert r['initial']==rec['files']['initial.json']
            assert digest(h['condition'])==rec['files']['condition.json']
            cond=json.loads(h['condition'])
            assert cond['group']=='C' and cond['scene']==scene and cond['started_empty'] and not cond['disturb']
            assert digest(h['executed'])==rec['files']['executed.json']
            assert r['seed']==scene['seed'] and executed['end']>=executed['start']
            assert r['reused']==int(c=='development' and m=='stock')
            if r['reused']:assert r['receipt']==seal['baselines'][key]
            else:
                assert rec['seal']==executed['seal']==snap['seal']
                assert epoch<=executed['start']<1798415400
            if c=='development' and pre:
                assert digest(h['source'])==pre['development'][key+'/'+m]
                assert executed['end']<=pre['epoch']
            assert set(z['files'])==set(rec['files'])|{'complete.json'}
            for name,d in z['files'].items():
                assert d['sha256']==(r['receipt'] if name=='complete.json' else rec['files'][name])
                files.append(dict(path=r['source']+'/'+name,bytes=d['bytes'],sha256=d['sha256']))
            verify_score(r,z['witness'],rec)
    not_done={'/'.join([c,k,m]) for c,k in scheduled for m in MODES if (c,k,m) not in rows}
    marked=[a for x in snap['debt'].values() for pending in x.values() for a in pending]
    assert not_done==set(marked) and len(marked)==len(not_done)
    assert len({v['path'] for v in files})==len(files)
    return [rows[c,k,m] for c,k in scheduled for m in MODES if (c,k,m) in rows],files

def paired(rows):
    data={(r['test'],r['key'],r['mode']):r for r in rows}
    out=[]
    for b in rows:
        c,k=b['test'],b['key']
        f=data.get((c,k,'fit'))
        if not f or b['mode']!='stock':continue
        for field in ['initial','seed','camera_start','mesh_start','S0_pct','S0_stable','seal']:
            assert b[field]==f[field],(c,k,field)
        z=dict(test=c,key=k,batch=int(k[4:])//BATCH+1 if c=='supplement' else 0,
          seed=b['seed'],initial=b['initial'],same_first_rgb=b['camera_start'],same_first_mesh=b['mesh_start'])
        for field in (*STAGES,'est_first'):
            value=(int(bool(b[field])),int(bool(f[field])))
            z[field]={(1,0):'loss',(0,1):'gain',(0,0):'both_fail',(1,1):'both_pass'}[value]
            for r in (b,f):z[r['mode']+'_'+field]=r[field]
        for r in (b,f):
            for h in ['network','network_held','actual_stop','wall_s','receipt','pinch_edge','pinch_track_mid_mm',
                      'pinch_track_normal_deg','pinch_true_shallow_mm','pinch_true_max_offset_mm','pinch_truth_blocked',
                      'pinch_method','pinch_true_ids','pinch_est_ids','first_hit','failure']:
                z[r['mode']+'_'+h]=r.get(h)
        out.append(z)
    return out

def agg(rows,pairs,cohort):
    a=[r for r in rows if r['test']==cohort]
    b=[r for r in pairs if r['test']==cohort]
    g={};metrics={};out=dict(complete=len(a),pairs=len(b),physical_fail=sum(not r['passed'] for r in a))
    for name in ['first','passed']:
        for relation in ['gain','loss','both_pass','both_fail']:
            out[name+'_'+relation]=[r['key'] for r in b if r[name]==relation]
    for mode in MODES:
        s=[r for r in a if r['mode']==mode]
        names=['first','est_first','first_false_pos','first_false_neg','S1_safe','rescan','second',
             'S2_safe','passed','network','network_held','observations','targets_checked']
        g[mode]=dict(n=len(s),**{f:sum(int(r[f] or 0) for r in s) for f in names})
        med={}
        for name in ['track_mid_mm','track_normal_deg','true_shallow_mm','true_max_offset_mm','true_margin_mm']:
            vs=[r['pinch_'+name] for r in s if r.get('pinch_'+name) is not None]
            med[name]=dict(n=len(vs),value=median(vs) if vs else None)
        stages={k:dict(passed=sum(bool(r[k]) for r in s),reached=sum(r[k] is not None for r in s)) for k in STAGES}
        kinds={k:[r['key'] for r in s if r.get('pinch_method')==k] for k in ('vertex','linear_edge')}
        assert sum(map(len,kinds.values()))==g[mode]['first']
        metrics[mode]=dict(stages=stages,binding=kinds,median=med,intersection=sum(bool(r['hit_pairs']) for r in s),
            blocked=sum(r.get('pinch_truth_blocked',0) for r in s),
            no_candidate=sum(not r['pinch_found'] for r in s),
            shallow=sum(r.get('pinch_true_shallow_mm',0)<0 for r in s),
            outside=sum(r.get('pinch_true_max_offset_mm',0)>2 for r in s))
    out.update(by_mode=g,details=metrics)
    return out

def report(src,stats):
    lines=['# M9.2　局部被边拟合能否提高实际夹持率',
      '[选取方法与同帧检查](validation/ALIGNMENT.md) · [闭环回合](episodes.csv) · [逐初态配对](pairs.csv) · [每批结果](batches.csv) · [机器汇总](summary.json) · [参数锁定](lock.json) · [服务器文件](server_files.csv.gz)',
      '本次只比较丙组的原版和改版。两者都从空爪重新落被，只用实时顶视单帧 RGB，不请求 MPPI。原版直接沿用 M9。改版只在首抓扫描和跟踪中，从被边和向内相邻的两排材料点分别拟合直线。每次闭合仍用原预测网格做夹持估计，真实绑定规则不变。达到原有物理或运动学终止条件就结束，没有重试。',
      '开发组复用已完成的 7 条原版丙组闭环。补充组使用预先锁定的分层随机序列，和 M7 的全部旧划分按位姿和种子双重去重。单位为相同初态的一对原版与改版，开发与补充分开，不能与正式预留组相加。']
    t=[['组别','已复核','配对','原版首抓','改版首抓','首抓新增 / 失去','原版整轮','改版整轮','整轮救回 / 变差']]
    for c in SETS:
        g=stats[c];a,b=[g['by_mode'][m] for m in MODES]
        fmt=lambda z,k:f"{z[k]}/{z['n']}" if z['n'] else '—'
        change=lambda x:f"{len(g[x+'_gain'])} / {len(g[x+'_loss'])}"
        t.append([LABEL[c],g['complete'],g['pairs'],fmt(a,'first'),fmt(b,'first'),change('first'),
                       fmt(a,'passed'),fmt(b,'passed'),change('passed')])
    lines.append(md(t))
    for c in SETS:
        g=stats[c];debt=src['debt'][c]
        if not g['complete']:continue
        lines.append('## '+LABEL[c])
        txt=lambda ids:'、'.join(ids) or '无'
        lines.append('首抓新增 '+txt(g['first_gain'])+'。首抓失去 '+txt(g['first_loss'])+'。两版均抓住 '+txt(g['first_both_pass'])+'。')
        lines.append('整轮救回 '+txt(g['passed_gain'])+'。整轮变差 '+txt(g['passed_loss'])+'。同成 '+txt(g['passed_both_pass'])+f"。同败 {len(g['passed_both_fail'])} 对。")
        tc=[['版本','实抓边段','实抓单点','夹空误报持被','持被误报空','掀开目标','S1 合格','重抓','盖回目标','S2 合格','全程相交回合']]
        tp=[['版本','跟踪中点 mm','法向 °','最浅深度 mm','最大法向偏离 mm','入口受阻','深度不足','法向越界']]
        tq=[['版本','首抓闭合','网络步','真持被时调用','当前 RGB 帧数','核对选边 / 跟踪次数']]
        for mode,name in zip(MODES,['原版','改版']):
            x=g['by_mode'][mode];b=g['details'][mode];st=b['stages'];me=b['median']
            count=lambda k:f"{st[k]['passed']}/{st[k]['reached']}" if st[k]['reached'] else '—'
            tc.append([name,len(b['binding']['linear_edge']),len(b['binding']['vertex']),x['first_false_pos'],
                 x['first_false_neg'],*[count(k) for k in ['S1_target','S1_safe','second','S2_target','S2_safe']],b['intersection']])
            tp.append([name,*[f"{v['value']:.3f} ({v['n']})" if v['n'] else '—' for v in list(me.values())[:4]],
                       b['blocked'],b['shallow'],b['outside']])
            tq.append([name,st['first']['reached'],x['network'],x['network_held'],x['observations'],x['targets_checked']])
        lines+=[md(tc),md(tp),md(tq)]
        lines.append(f"已复核 {g['complete']}，含物理失败 {g['physical_fail']}，中断 {len(debt['incomplete'])}，运行中 {len(debt['active'])}，待复核 {len(debt['unmeasured'])}，本批已列入但未启动 {len(debt['pending'])}。")
    lines+=['阶段分母为实际测到该指标的回合。中点、法向、最浅深度和最大法向偏离列为中位数，括号内为可测数。夹爪横向 ±8 mm 的两个检查点都应在 0 到 12 mm 深度、±2 mm 法向范围内。两类越界可以重叠。跨距不足时没有对应的采样对。单点绑定和边段绑定均按原 M5 规则计入，不表示实物抓持已可靠。',
        '每个配对核对初始被面、机器人状态、同刻原图和策略输入网格摘要。以所有已完成样本给出组内数，只用完整配对统计新增和失去。配对表对未到达的中间阶段保留空单元格，汇总“达到”时计作没有完成该阶段。没有用任何新初态结果调整算法。',
        '核验范围包括冻结来源、分层随机序列、完成回执、评分、实时观测时刻、拟合位姿、夹入几何、闭合证据、网络接管与组间配对。每份闭环记录包含服务器相对路径。原始模型和全轨迹保留在 `'+src['root']+'`。']
    return '\n\n'.join(lines)+'\n'

def rebuild(folder,build=False):
    snap,seal,pre,scheduled=validate_revision(folder)
    a,files=content(folder,snap,seal,pre,scheduled)
    b=paired(a)
    stats={key:agg(a,b,key) for key in SETS}
    batches=[]
    for i in range(snap['batches']):
        eps=[r for r in a if r['test']=='supplement' and int(r['key'][4:])//BATCH==i]
        sub=[z for z in b if z['batch']==i+1]
        st=agg(eps,sub,'supplement')
        one=dict(batch=i+1,complete=len(eps),pairs=len(sub),physical_fail=st['physical_fail'])
        for k in ['first','passed']:
            for m in MODES:one[m+'_'+k]=st['by_mode'][m][k]
            for event in ('gain','loss','both_pass','both_fail'):one[k+'_'+event]=len(st[k+'_'+event])
        batches.append(one)
    stats.update(records=len(a),file_count=len(files),file_bytes=sum(r['bytes'] for r in files))
    data={'episodes.csv':data_csv(a),'pairs.csv':data_csv(b),'batches.csv':data_csv(batches),
          'server_files.csv.gz':data_csv(files),'summary.json':original_json(stats),'RESULTS.md':report(snap,stats)}
    for name,txt in data.items():
        p=folder/name
        if build:p.write_bytes(gzip.compress(txt.encode(),mtime=0) if name.endswith('.gz') else txt.encode())
        assert (gzip.decompress(p.read_bytes()) if name.endswith('.gz') else p.read_bytes())==txt.encode(),name
    if not build:
        inventory=(folder/'SHA256SUMS').read_bytes().decode().splitlines()
        tracked=set()
        for line in inventory:
            checksum,k=line.split('  ',1)
            assert sha(folder/k)==checksum and (folder/k).resolve().is_relative_to(folder.resolve())
            tracked.add(k)
        assert len(tracked)==len(inventory)
        assert tracked=={p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file() and p.name!='SHA256SUMS'}
    return stats

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,default=HERE/'revision')
    x=p.parse_args()
    info=rebuild(x.input)
    print('Verified revision',info['records'],info['file_count'],info['file_bytes'])
    for c in SETS:
        s=info[c]
        print(c,s['pairs'],'pairs',[(m,s['by_mode'][m]['first'],s['by_mode'][m]['passed']) for m in MODES],
              'gained',s['first_gain'],'lost',s['first_loss'])
