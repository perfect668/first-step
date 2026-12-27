"""Validate paired intervention and reconstruct jaw errors without EnJade."""
from pathlib import Path
import argparse,csv,io,json,hashlib
from statistics import median
import numpy as np

HERE=Path(__file__).resolve().parent
EVAL={'first':'首抓','again':'旧 S1 重抓'}
CN={'RGB':'单帧','oracle':'真值替换'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def md(rows):return '\n'.join('|'+'|'.join(map(str,r))+'|' for r in [rows[0],['---']*len(rows[0]),*rows[1:]])
def csvtext(rows):
    stream=io.StringIO()
    w=csv.DictWriter(stream,list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return stream.getvalue()
def unit(x):return x/np.linalg.norm(x)
def frame(a):
    a,b,c=np.asarray(a,dtype=float)
    t=unit(b-a)
    return (a+b)/2,t,unit(np.cross(t,c-a))
def angle(x,y):return np.rad2deg(np.arccos(np.clip(x@y,-1,1)))
def equal(a,b,atol=3.e-6):np.testing.assert_allclose(a,b,atol=atol,rtol=1.e-7)
def jaw(q,tip):
    a,b=(np.array(q)-tip[:3,3])@tip[:3,:3]*1000
    out={'depth_mm':-(a[2]+b[2])/2,'normal_mm':(a[1]+b[1])/2,
         'spans':int(min(a[0],b[0])<=-8 and max(a[0],b[0])>=8)}
    if out['spans']:
        u,v=[a+(b-a)*(x-a[0])/(b[0]-a[0]) for x in [-8,8]]
        gap=min(2-abs(u[1]),2-abs(v[1]),-u[2],-v[2],12+u[2],12+v[2])
        out.update(depth_minus_mm=-u[2],depth_plus_mm=-v[2],y_minus_mm=u[1],y_plus_mm=v[1],
               margin_mm=gap,inside=int(gap>=0),shallow_mm=min(-u[2],-v[2]),max_offset_mm=max(abs(u[1]),abs(v[1])))
    return out

def validate(proof):
    d=proof['data']
    assert d['tested']==len(proof['tests'])
    assert sum(x['blocked'] for x in proof['tests'])==d['rejected']
    assert sum(x['truth_blocked'] for x in proof['tests'])==d['tested_truth_blocked']
    oracle=d['mode']=='oracle'
    assert oracle==(not d['scan_rgb'])
    assert d['scan_tick']==(1440 if d['stage']=='first' else proof['prefix']['tick'])
    if not d['found']:
        assert not d['closed'] and not d['bound']
        return
    assert not d['blocked'] and any(x['i']==d['edge'] and not x['blocked'] and
            x['truth_blocked']==d['truth_blocked'] for x in proof['tests'])
    for tag,z in [('scan',proof['scan'])]+([('track',proof['tracking'][-1])] if proof['tracking'] else []):
        gt=frame(z['actual'])
        if oracle:assert z['actual']==z['estimate']
        est=frame(z['estimate'])
        for k,a in zip(('p','t','normal'),est):equal(z['measured'][k],a)
        equal(np.linalg.norm(gt[0]-est[0])*1000,d[tag+'_mid_mm'])
        equal(angle(gt[1],est[1]),d[tag+'_tangent_deg'])
        equal(angle(gt[2],est[2]),d[tag+'_normal_deg'])
        assert z['tick']==d[tag+'_tick']
    if not d['closed']:return
    c=proof['closed']
    assert len(c['rgb'])==64 and c['rgb']==d['close_rgb']
    for s,label,k in [('capture','true','bound'),('inferred','est','predicted')]:
        a=c[s];assert a['tick']==d['close_tick'] and bool(a['ids'])==bool(d[k])
        assert ' '.join(map(str,a['ids']))==d[label+'_ids']
        if a['ids']:
            assert a['method'] in ('linear_edge','vertex')
            x=np.abs(np.asarray(a['samples_m'])*1000)
            assert (x<=[9.,2.,12.]).all() and np.max(np.asarray(a['samples_m'])[:,2])<=0
    for tag,q in [('true',c['actual']),('est',c['estimate'])]:
        for k,v in jaw(q,np.asarray(c['tip'])).items():equal(v,d[tag+'_'+k])
    for name in ['normal','depth']:equal(d['est_'+name+'_mm']-d['true_'+name+'_mm'],d[name+'_error_mm'])
    close=1000*(np.mean(c['estimate'],axis=0)-np.mean(c['actual'],axis=0))
    equal(np.linalg.norm(close),d['close_mid_mm'])

def summarize(folder):
    src=load(folder/'branches.json')
    audit=src['phase']=='all'
    assert len(src['missing_ab00_S1'])==3 and all(x['states']==['S0'] for x in src['missing_ab00_S1'])
    assert all(sha(HERE/f)==h for f,h in src['inputs'].items())
    files=list(csv.DictReader(io.StringIO((folder/'branch_files.csv').read_bytes().decode())))
    inventory={r['path']:r['sha256'] for r in files}
    assert len(inventory)==len(files)
    rows={}
    for proof in src['rows']:
        r=proof['data']
        assert inventory[r['path']+'/complete.json']==r['receipt']
        assert inventory[r['path']+'/initial.json']==r['initial']
        assert r['key'] in ['tr00',*[f'ab0{i}' for i in range(6)]]
        assert r['wall_s']>0
        if r['mode']=='RGB' and r['stage']=='first' and r['reused']:
            formal=load(HERE/'evidence/freeze.json') if (HERE/'evidence/freeze.json').is_file() else None
            if formal:assert formal['old_checks']['old'][r['key']]['C']['receipt']==r['receipt']
        validate(proof)
        ix=(r['stage'],r['key'],r['mode'])
        assert ix not in rows
        rows[ix]=r
    assert len(rows)==(26 if audit else 8)
    csvrows=list(csv.DictReader(io.StringIO((folder/'branches.csv').read_bytes().decode())))
    assert len(rows)==len(csvrows)
    for r,c in zip(rows.values(),csvrows):
        assert all(c[k]==str(v) for k,v in r.items()),[k for k,v in r.items() if str(v)!=c[k]]
    pairs=[]
    for (s,k,m),v in rows.items():
        if m!='RGB':continue
        o=rows[s,k,'oracle']
        for f in ('initial','start','start_q','scan_tick','prefix_q120','n120','n24'):assert o.get(f)==v.get(f)
        if s=='again':assert v['n120']==v['scan_tick']-1439 and v['n24']*5==v['n120']+4
        result={1:'gain',0:('same_hold' if v['bound'] else 'same_empty'),-1:'loss'}[o['bound']-v['bound']]
        pairs.append(dict(stage=s,key=k,tick=v['scan_tick'],identical_start=v['start'],result=result,
            rgb_edge=v.get('edge',''),oracle_edge=o.get('edge',''),same_selected=int(o.get('edge')==v.get('edge')) if
                o['found'] and v['found'] else '',rgb_bound=v['bound'],oracle_bound=o['bound'],
            rgb_est=v.get('predicted',''),oracle_est=o.get('predicted',''),rgb_receipt=v['receipt'],oracle_receipt=o['receipt']))
    assert len(pairs)*2==len(rows)
    a={};t=[['开发分支','配对','单帧实抓','替换实抓','变为夹住','变为夹空','同抓住','同夹空','选中同一段']]
    for s,title in EVAL.items():
        ps=[r for r in pairs if r['stage']==s]
        take=lambda f:sum(r['result']==f for r in ps)
        a[s]=dict(pairs=len(ps),gain=take('gain'),loss=take('loss'),same_hold=take('same_hold'),
            same_empty=take('same_empty'),same_edge=sum(r['same_selected']==1 for r in ps),
            both_chosen=sum(r['same_selected']!='' for r in ps))
        for m in CN:
            sub=[r for (stage,_,mode),r in rows.items() if stage==s and mode==m]
            count=lambda key:sum(r.get(key,0) for r in sub)
            ids=lambda f:[r['key'] for r in sub if f(r)]
            metrics=['scan_mid_mm','track_mid_mm','track_normal_deg','track_tangent_deg',
                     'close_mid_mm','close_normal_deg','depth_error_mm','true_depth_mm','true_shallow_mm',
                     'true_max_offset_mm','true_margin_mm']
            vals={k:[r[k] for r in sub if k in r] for k in metrics}
            a[s][m]=dict(found=count('found'),closed=count('closed'),bound=count('bound'),belief=count('predicted'),
                 single_vertex=ids(lambda r:r.get('method')=='vertex'),edge_binding=ids(lambda r:r.get('method')=='linear_edge'),
                 blocked=count('truth_blocked'),hit=sum(bool(r.get('hit_ticks')) for r in sub),
                 false_hold=ids(lambda r:r.get('predicted') and not r['bound']),
                 false_empty=ids(lambda r:r['bound'] and not r['predicted']),
                 shallow=ids(lambda r:r.get('true_shallow_mm',0)<0),
                 off=ids(lambda r:r.get('true_max_offset_mm',0)>2),
                 medians={k:median(v) for k,v in vals.items() if v})
        b=a[s]
        t.append([title,len(ps),b['RGB']['bound'],b['oracle']['bound'],b['gain'],b['loss'],b['same_hold'],
                  b['same_empty'],f"{b['same_edge']}/{b['both_chosen']}"])
    counts=dict(branches=len(rows),used=sum(r['reused'] for r in rows.values()),
             replay_ticks=sum(r['n120'] for r in pairs_from_rows(rows)),files=len(files),bytes=sum(int(v['bytes']) for v in files))
    lines=['# M9.1　开发集抓取对照','[正式失败归因](FUNNEL.md) · [逐分支几何](branches.csv) · [逐初态比较](branch_pairs.csv) · [重放与测量证据](branches.json) · [原始文件清单](branch_files.csv)',
           '只在旧开发初态上替换选边和靠近时跟踪的被面观测。所有分支都执行原有 IK、夹口、闭合和物理规则，并在闭合后用同刻 RGB 判断。以下“夹住”按执行世界真实绑定计。真值替换只作诊断，所有数字都不计入单帧正式成绩。',md(t)]
    for s,title in EVAL.items():
        b=a[s];v=b['RGB'];o=b['oracle']
        lines.append('## '+title)
        lines.append(f"选中后按真值回查入口受阻，单帧 {v['blocked']}/{v['found']}，替换 {o['blocked']}/{o['found']}。实际进入时有相交 {v['hit']} 和 {o['hit']} 次。单帧分支 {len(v['shallow'])} 次至少一个样点未进入，{len(v['off'])} 次至少一个法向偏移超过 2 mm，两者可能重叠。")
        lines.append(f"闭合后的 RGB 在单帧分支误报夹住 {len(v['false_hold'])} 次、漏报夹住 {len(v['false_empty'])} 次。在真值替换分支，实际夹住的 {o['bound']} 次中仍漏报 {len(o['false_empty'])} 次。")
        lines.append(f"两点边段绑定，单帧 {len(v['edge_binding'])} 次、替换 {len(o['edge_binding'])} 次。单点绑定，单帧 {len(v['single_vertex'])} 次、替换 {len(o['single_vertex'])} 次。按 M5 两者都算已绑定，无法据此判断现实中的滑脱风险。")
        h=[['初态','分支','边起点','跟踪中点 mm','法向 °','闭合中点 mm','深度误差 mm','最浅 mm','偏离 mm','入口受阻','相交步','实抓 / 估计','绑定']]
        for (stage,k,m),r in rows.items():
            if stage!=s:continue
            def number(f):return f"{r[f]:.2f}" if f in r else '—'
            h.append([k,CN[m],r.get('edge','—'),*[number(f) for f in ('track_mid_mm','track_normal_deg','close_mid_mm',
                 'depth_error_mm','true_shallow_mm','true_max_offset_mm')],r.get('truth_blocked','—'),
                 r.get('hit_ticks','—'),f"{r['bound']} / {r['predicted']}" if r['closed'] else '未闭合',
                 {'vertex':'单点','linear_edge':'边段'}.get(r.get('method'),'—')])
        lines.append(md(h))
    lines+=['跟踪中点和法向是最后一次靠近前按所选材料段测得的误差。闭合中点与深度误差在闭合后的新 RGB 上重算，深度误差为预测减实际。表中最浅值取夹口局部横向 ±8 mm 两个采样点的较小夹入深度，偏离取两点中绝对法向偏移较大者。许可深度为 0 到 12 mm，法向在 ±2 mm 内，仍需满足跨距和遮挡规则。表中破折号表示无对应测量。材料段没有横跨两个采样点时，最浅深度和最大法向偏离均无定义。',
        '## 分叉一致性与边界',
        '首抓分支从相同参数自然落被。重抓分支从 tr00 的 M7 示范及 ab01 至 ab05 的 M7 B 轨迹开始，逐条指令在 EnJade 重放到原 S1。逐个 120 Hz 步核对位置、关节、夹口、工具及绑定编号，另按 24 Hz 核对速度、目标与其余状态。两分支分叉时的状态摘要必须相同。ab00 旧 A、B、C 都未达到 S1，保留首抓，缺少重抓对照。',
        '单帧首抓复用已完成的丙组记录，其余丙组从空爪走完整控制规则。表格只截取相同的抓取区段。新建的局部替换和旧 S1 分支在闭合后停止，不拿局部诊断的整轮评分判定绑定。没有可行进路时记录为未闭合。每个分支的扫描、跟踪、估计和物理夹持分开存档。',
        f"服务器结果目录 `{src['evidence']}/dev/m91`。共 {counts['branches']} 个完成分支，含复用 {counts['used']} 个。原始文件按服务器 M9 根目录相对路径登记，位置、大小和 SHA-256 均可查。"]
    return {'branch_pairs.csv':csvtext(pairs),'BRANCHES.md':'\n\n'.join(lines)+'\n',
        'branch_summary.json':json.dumps(dict(counts=counts,stages=a),indent=2,ensure_ascii=False)+'\n'}

def pairs_from_rows(rows):return (r for (s,k,m),r in rows.items() if s=='again' and m=='RGB')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,default=HERE/'diagnosis')
    p.add_argument('--build',action='store_true')
    x=p.parse_args()
    for name,data in summarize(x.input).items():
        file=x.input/name
        if x.build:file.write_bytes(data.encode())
        assert file.read_bytes()==data.encode(),file
    print('Paired interventions and jaw coordinates verified',load(x.input/'branch_summary.json')['counts'])
