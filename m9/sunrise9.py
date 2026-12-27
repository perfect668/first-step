"""Generate the Chinese morning handoff and a transparent paired analysis.
Read-only on the three evidence directories. Standard library only.
"""
import argparse,csv,io,json,os,hashlib
from collections import Counter
from belief9 import classify
from datetime import datetime
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent
MODES=('stock','fit')
SETS=(('development','旧开发'),('supplement','新初态'))
TESTS=(('normal','正常'),('disturb','受扰'))
COMMITS=[('正式四组','054ec5d5ff8ef7cadfef71fd67bf8176fb1c9c59'),
         ('开发诊断','a229d96f0d6a7904743c965740dac39b0888e6c3'),
         ('改版锁定与开发闭环','f60a308524cdc1e139b99cadc0a8dea823be8f71')]
NEXT='cd /root/gpufree-data/silr-enjade && bash first-step/m9/continue9.sh --next-batch'
def read(p):return json.loads(p.read_bytes())
def csvrows(p):return list(csv.DictReader(io.StringIO(p.read_bytes().decode())))
def rows(table):
    out=io.StringIO()
    w=csv.DictWriter(out,list(table[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(table)
    return out.getvalue()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ids(keys):return '、'.join('`'+v+'`' for v in keys) or '无'
def grid(data):
    assert all(len(r)==len(data[0]) for r in data)
    return '\n'.join('| '+' | '.join(map(str,line))+' |' for line in
                     [data[0],['---']*len(data[0]),*data[1:]])
def change(a,b):
    return ('both_fail','gain','loss','both_pass')[int(a)*2+int(b)]
def flags(r):
    h=r['first']=='1'
    seen=r['est_first']=='1'
    closed=r['pinch_closed']=='1'
    assert not h or closed
    hit=bool(r['first_hit']) and closed and int(r['first_hit'])<=int(r['pinch_close_tick'])
    assert not h or r['pinch_method'] in ('vertex','linear_edge')
    over=closed and r['pinch_true_max_offset_mm']!='' and float(r['pinch_true_max_offset_mm'])>2.
    shallow=closed and r['pinch_true_shallow_mm']!='' and float(r['pinch_true_shallow_mm'])<0.
    return dict(first=h,closed=closed,reported=seen,fp=closed and seen and not h,fn=h and not seen,
           single=h and r['pinch_method']=='vertex',segment=h and r['pinch_method']=='linear_edge',
           before_or_at_close=hit,held_no_hit_to_close=h and not hit,held_and_recognized=h and seen,
           held_recognized_no_hit=h and seen and not hit,
           held_recognized_clean_trajectory=h and seen and not r['first_hit'],
           blocked=r['pinch_truth_blocked']=='1',
           shallow=shallow,over=over,shallow_and_over=shallow and over,
           s1=r['S1_safe']=='1',s2=r['S2_safe']=='1',rescan=r['rescan']=='1',
           second=r['second']=='1',missed_regrip=r['second']=='0' and r['est_second']=='1',
           passed=r['passed']=='1')
MEASURE=['pinch_track_mid_mm','pinch_track_normal_deg','pinch_true_shallow_mm',
         'pinch_true_max_offset_mm','pinch_true_margin_mm']
def paired(v,rr,pp):
    source={(e['test'],e['key'],e['mode']):e for e in rr}
    assert len(source)==len(rr)==v['records']
    items=[];summaries={}
    for c,title in SETS:
        work=[p for p in pp if p['test']==c]
        assert len(work)==len({p['key'] for p in work})==v[c]['pairs']
        store={m:[] for m in MODES}
        for p in work:
            key=p['key']
            pair=[source[c,key,m] for m in MODES]
            for f in ('initial','seed','camera_start','mesh_start','seal'):assert pair[0][f]==pair[1][f]
            info=dict(test=c,key=key,batch=p['batch'],first=p['first'],passed=p['passed'])
            for m,r in zip(MODES,pair):
                assert r['group']=='C' and r['mppi']=='0' and r['completed']=='1'
                mapped=flags(r)
                store[m].append(mapped)
                info.update({m+'_'+name:int(a) for name,a in mapped.items()})
                info.update({m+'_'+name:r.get(name,'') for name in
                    ['first_hit','pinch_close_tick','pinch_edge','pinch_method','pinch_true_ids',
                     'pinch_est_ids','S1_pct','S1_stable','regrip_true_ids','regrip_est_ids','S2_pct',
                     'network','network_held','actual_stop',*MEASURE]})
            for k in ['first','passed','held_no_hit_to_close','held_recognized_no_hit','held_recognized_clean_trajectory','s1','s2','second','fp','fn']:
                x=change(info['stock_'+k],info['fit_'+k])
                if k in info:assert x==info[k]
                info[k]=x
            for name in MEASURE:
                a,b=(r[name] for r in pair)
                info['delta_'+name]=round(float(b)-float(a),9) if a and b else None
            items.append(info)
        matched=[p for p in items if p['test']==c]
        totals={m:{k:sum(s[k] for s in series) for k in series[0]} for m,series in store.items()}
        outcomes={k:{x:[p['key'] for p in matched if p[k]==x] for x in ('gain','loss','both_pass','both_fail')}
                for k in ('first','passed','held_no_hit_to_close','held_recognized_no_hit','held_recognized_clean_trajectory','s1','s2','second','fp','fn')}
        for k in ('first','passed'):
            for label,keys in outcomes[k].items():assert set(keys)==set(v[c][k+'_'+label])
        metrics={}
        for name in MEASURE:
            have=[p for p in matched if p['delta_'+name] is not None]
            if not have:continue
            ds=[p['delta_'+name] for p in have]
            metrics[name]=dict(n=len(ds),delta=median(ds),lower=sum(a<0 for a in ds),higher=sum(a>0 for a in ds),
                      **{m:median(float(p[m+'_'+name]) for p in have) for m in MODES})
        calls={m:{name:sum(int(p[m+'_'+name]) for p in matched)
                      for name in ('network','network_held')} for m in MODES}
        for m in MODES:
            assert calls[m]['network_held']<=calls[m]['network']
            if v[c]['by_mode'][m]['n']==len(work):
                for k,num in calls[m].items():assert v[c]['by_mode'][m][k]==num
        summaries[c]=dict(pairs=len(work),counts=totals,matched=outcomes,geometry=metrics,network=calls,
                           same_edge=sum(p['stock_pinch_edge']==p['fit_pinch_edge']!='' for p in matched))
    return items,summaries

def formal(base):
    r=read(base/'evidence/summary.json')
    a=csvrows(base/'evidence/episodes.csv')
    f=read(base/'diagnosis/funnel.json')['stats']
    errors=csvrows(base/'diagnosis/failure.csv')
    pairs=csvrows(base/'evidence/pairs.csv')
    receipt=read(base/'completed_m9.json')
    assert receipt['status']=='verified' and len(errors)==len(a)==receipt['episodes']==160
    assert receipt['integrity']['sha256']==digest(base/'evidence/SHA256SUMS')
    assert receipt['report']==digest(base/'RESULTS.md') and receipt['review']==digest(base/'review.html')
    assert receipt['summaries']==digest(base/'evidence/summary.json')
    table=[['条件','组别','首抓','S1 合格','重抓','S2 合格','整轮','网络调用','实际修正','其中真持被']]
    info={}
    for c,t in TESTS:
        part=[x for x in a if x['test']==c]
        keys=sorted({x['key'] for x in part})
        assert len(part)==80 and len(keys)==20
        by={(x['key'],x['group']):x for x in part}
        for k in keys:
            assert len({by[k,g]['initial'] for g in 'ABCD'})==1
        for g,label in zip('ABCD','甲乙丙丁'):
            sub=[x for x in part if x['group']==g]
            assert len(sub)==20 and all(x['completed']=='1' for x in sub)
            s=f[c][g]
            vals=[]
            for k in ('first','S1_safe','second','S2_safe','passed'):
                val=sum(x[k]=='1' for x in sub)
                assert val==r[c]['groups'][g]['stages'][k]['success']
                vals.append(f'{val}/20')
            assert vals[-1]=='0/20'
            u=s['steps']
            table.append([t,label,*vals,u['network'],u['changed'] if g in 'BD' else '—',
                          u['changed_while_held'] if g in 'BD' else '—'])
        for name in ('B-A','D-C'):
            src=[p for p in pairs if p['test']==c and p['pair']==name]
            assert len(src)==20 and all(p['outcome']=='both_fail' for p in src)
            assert sum(p['neither_net']=='1' for p in src)==r[c]['pairs'][name]['neither']
        assert f[c]['D']['episodes']['failed_before_mppi']==20 and f[c]['B']['episodes']['failed_before_mppi']==6
        assert all(r[c]['groups'][g]['closures']['1']['matrix']==dict(tp=1,fp=13,tn=6,fn=0) for g in 'CD')
        def diff(phase):
            return Counter(change(by[k,'A'][phase]=='1',by[k,'B'][phase]=='1') for k in keys)
        info[c]=dict(s1=diff('S1_safe'),s2=diff('S2_safe'),n=len(part),keys=len(keys),
                 physical_fail=sum(x['passed']=='0' for x in part),pairs=r[c]['pairs'])
    d=next(x for x in errors if x['key']=='m9_17' and x['group']=='D' and x['test']=='normal')
    assert (d['first_breach_tick'],d['first_network'],d['first_breach'])==('1872','2130','intersection')
    env={k:sum(d[k] for d in r['impact'].values()) for k in ('applied','stopped','no_effective_pinch')}
    assert env==dict(applied=32,stopped=23,no_effective_pinch=25)
    return table,info,env

def state(base,s,v):
    scheduled=s['batches']*4
    block=sorted((base/'revision/blocks').glob('block_*.json'))
    keys=[r['id'] for b in block for r in read(b)['rows']]
    assert len(keys)==20*len(block) and len(keys)>=scheduled
    counts={k:len(a) for k,a in s['debt']['supplement'].items()}
    assert v['supplement']['complete']+sum(counts.values())==2*scheduled
    assert all(not a for a in s['debt']['development'].values())
    assert v['development']['complete']==14 and v['development']['pairs']==7
    part=s['debt']['supplement']
    remaining=sorted({n.split('/')[1] for names in part.values() for n in names})
    future=keys[scheduled:]
    nxt=(remaining+future+[f's92_{scheduled+i:04d}' for i in range(4)])[0]
    events=dict(snapshot=s['now'],deadline=s['deadline'],batch_count=s['batches'],
         dispatched_placements=scheduled,unfinished=remaining,reserve=future,counts=counts,next_id=nxt,
         full_server_rehash=s['verified_all_server_bytes'],queue_closed=False)
    if (base/'night/ended.json').exists():
        prog=read(base/'progress.json')
        closing=read(base/'night/ended.json')
        assert s['verified_all_server_bytes'] and not s['running'] and not s['issues']
        assert not prog['running'] and prog['post']['now']==s['now']
        assert prog['queue']==closing['queue'] and prog['stopped']==closing['stopped']
        assert prog['deadline']==closing['deadline']==s['deadline']
        events.update(queue_closed=True,stopped=closing['stopped'])
    return events


def report(base,s,v,stages,main,branches,stats,events,tables):
    extra=stats['supplement']
    n=extra['pairs'];b,a=(extra['counts'][m] for m in MODES)
    t=events['snapshot']
    stamp=datetime.fromisoformat(t).strftime('%Y 年 %m 月 %d 日 %H:%M:%S')
    scope='收尾复核' if s['verified_all_server_bytes'] else '滚动快照'
    result='两个版本均未完成整轮。' if not b['passed']+a['passed'] else (
           f"原版和改版整轮通过分别为 {b['passed']}/{n}、{a['passed']}/{n}。")
    pairs=extra['matched']
    signs=lambda k:f"{len(pairs[k]['gain'])} 次新增、{len(pairs[k]['loss'])} 次失去"
    opening=['# H1 掀被与盖回仿真实验晨报',
        f'北京时间 {stamp}　·　{scope}　·　仅仿真',
        '[四组同屏](evidence/media/m9_00.mp4) · [新初态两版慢放](diagnosis/media/s92_0003.mp4) · '
        '[开发首抓三栏](diagnosis/media/ab01_first.mp4) · [12 段录像与夹口图](morning.html) · [逐步复盘](review.html)',
        ' · '.join(f'[{label} {commit[:7]}](https://github.com/perfect668/first-step/commit/{commit})' for label,commit in COMMITS),
        '**单帧视觉没有通过正式整轮测试，MPPI 也没有救回或弄差任何完整回合。** 正常组 20 次首抓里，真值定位夹住 15 次，单帧定位只夹住 1 次。另有 13 次夹空却判断已夹住。推演开始时，丁组能挽回整轮的机会已经丢失。',
        f"**只改首抓定位后，新铺放的 {n} 个完整配对中，真实首抓从 {b['first']} 次变为 {a['first']} 次。** 逐对看有 {signs('first')}。{result}"
        f"其中实际夹住、视觉判对且截至闭合没有相交的配对计数为原版 {b['held_recognized_no_hit']}、改版 {a['held_recognized_no_hit']}。"]
    # One row per condition. Do not sum shared initial states or reused development paths.
    front=[['阶段','已完成','完整配对','结果（按完整配对）','整轮救回 / 变差','任务失败','中断','未启动']]
    for c,name in TESTS:
        m=main[c]
        front.append(['正式 · '+name,m['n'],str(m['keys'])+' 个四组初态','甲乙丙丁各 0/20',
                        '乙对甲、丁对丙均 0 / 0',m['physical_fail'],0,0])
    front.append(['开发抓取诊断',branches['counts']['branches'],'7 首抓 + 6 重抓','实抓 0→6、1→5','不计整轮','不计整轮',0,0])
    for c,name in SETS:
        v0=v[c];s0=stats[c]
        x,y=[s0['counts'][m] for m in MODES]
        debt=s['debt'][c]
        front.append(['双线拟合 · '+name,v0['complete'],v0['pairs'],
             f"首抓 {x['first']}→{y['first']}，整轮 {x['passed']}→{y['passed']}",
             f"{len(v0['passed_gain'])} / {len(v0['passed_loss'])}",v0['physical_fail'],
             len(debt['incomplete']),len(debt['pending'])])
    opening.extend([grid(front),
       '任务失败计入已完成。正常与受扰使用同一批初态，不能当成 40 个独立初态。开发诊断以分支计，7 条旧原版闭环被改版对照复用，未重复执行。未到达的阶段在明细中留空，配对变化只取两版都有结果的初态。'])
    t1=main['normal']['s1'];t2=main['normal']['s2']
    part1=['## 首抓先于 MPPI，整轮和阶段结果要分开看',
       '甲用仿真真值，丙用当前顶视 RGB。乙和丁分别在这两条线上加 MPPI。表中阶段都按 20 个初态计，后三列按控制步计。S1 和 S2 分别检查掀开与盖回后的覆盖、误露、头面和落稳，整轮还检查全程相交、穿透、抓放和运动限制。',
       grid(stages),
       '正常和受扰两种条件下，丁对丙、乙对甲各有 20 对同败、0 对同成。乙有 6/20，丁有 20/20 已在首次推演前触发失败条件，含未进入推演的回合。丙丁有 6 对都没调用网络，无法评价这些初态的推演效果。另 13 对在空爪上继续执行。唯一真正夹住的 [m9_17](evidence/media/m9_17.mp4) 在第 1872 步相交，首次推演在第 2130 步。',
       f"正常真值组的 S1 合格从 3 次升到 6 次，逐对新增 {t1['gain']} 次、失去 {t1['loss']} 次。S2 合格从 6 次降到 5 次，新增 {t2['gain']} 次、失去 {t2['loss']} 次。阶段变化未带来整轮通过。单帧首抓的 19 次夹空中，19 次有样点未进入，14 次还超出法向范围。",
       '受扰试验中确实推动自由被边 32/80 次，另有 25 次到达施扰进度但没有真实持被，23 次提前停止。[受扰 m9_17](evidence/media/disturb_m9_17.mp4) 中丁组第二抓只绑定了材料点 1864，未通过盖回验收。',
       '[正式报告与耗时分布](RESULTS.md) · [160 回合](evidence/episodes.csv) · [四项配对比较](evidence/pairs.csv) · [实际扰动及偏差](evidence/impact.csv) · [首个失败环节](diagnosis/FUNNEL.md) · [逐轨迹失败时钟](diagnosis/failure.csv)']
    f=branches['stages']['first'];r=branches['stages']['again']
    assert (f['RGB']['bound'],f['oracle']['bound'],r['RGB']['bound'],r['oracle']['bound'])==(0,6,1,5)
    assert sum(len(i['oracle']['false_empty']) for i in [f,r])==9
    part2=['## 用旧开发初态查明抓取失败',
        '只将选边和靠近时跟踪用的网格换成真值。两支共用同一起点、执行物理、夹爪几何和闭合后的 RGB 判断。开发首抓 0/7 → 6/7，旧 S1 重抓 1/6 → 5/6。真值替换后抓住的 11 次都是边段绑定，但有 9 次仍被 RGB 判断为夹空。两类错误分别出在定位和闭合后的夹持判断。',
        '再核对[夹住的具体材料编号](CLOSURE.md)，这 11 次真抓中只有 ab03 首抓完整认对了两点。另一次判断“夹住”来自 ab05 重抓，实际绑定 1866 和 1867，却只估计绑定 1864。9 次漏报中有 7 次预测法向超出范围，2 次预测段未横跨两个取样位置。',
        '旧 S1 的单帧重抓只有 `ab04` 成功绑定一个顶点 1863，期间记录到 51 个相交步。绑定点数只描述仿真几何。这个试验没有测真实载荷、滑移和织物损伤。',
        '[开发诊断方法](DIAGNOSIS.md) · [全部 13 对](diagnosis/branch_pairs.csv) · [逐分支误差、受阻和碰撞](diagnosis/BRANCHES.md)']
    counts=[['初态','版本','完整配对','真实首抓','边段 / 单点','误报 / 漏报','夹住且判对','且到闭合无相交','且全程无相交','S1 合格','真实重抓','S2 合格','整轮']]
    geom=[['初态','两侧均有记录','跟踪中点 mm','法向 °','最浅夹入 mm','最大偏离 mm','窗口余量 mm']]
    for c,name in SETS:
        stat=stats[c]
        for m,label in zip(MODES,['原版','拟合']):
            z=stat['counts'][m]
            counts.append([name,label,stat['pairs'],z['first'],f"{z['segment']} / {z['single']}",
                f"{z['fp']} / {z['fn']}",z['held_and_recognized'],z['held_recognized_no_hit'],
                z['held_recognized_clean_trajectory'],z['s1'],z['second'],z['s2'],z['passed']])
        vals=[stat['geometry'][k] for k in MEASURE]
        numbers=[z['n'] for z in vals]
        denom=str(numbers[0]) if len(set(numbers))==1 else '、'.join(map(str,numbers))
        geom.append([name,denom]+[f"{z['stock']:.3f} → {z['fit']:.3f}" for z in vals])
    diag=next(x for x in tables if x['key']=='s92_0003')
    assert diag['first']=='gain' and diag['passed']=='both_fail' and diag['fit_missed_regrip']
    loss=next(x for x in tables if x['key']=='s92_0009')
    assert loss['s1']=='loss' and loss['first']=='both_pass' and loss['passed']=='both_fail'
    assert int(loss['stock_first_hit'])==5076 and int(loss['fit_first_hit'])==1814
    fall=next(x for x in csvrows(base/'revision/episodes.csv') if x['key']=='s92_0009' and x['mode']=='fit')
    assert fall['S1_stable']=='0' and fall['S1_target']=='1'
    depth=extra['geometry']['pinch_true_shallow_mm']
    def net(m):
        z=extra['network'][m]
        total=z['network'];held=z['network_held']
        return f"{held}/{total}（{held/total:.1%}）" if total else '未调用'
    part3=['## 单项改动只影响第一次抓取的局部定位',
       '以丙组为基准，沿被边和相邻内侧各取 6 个材料点，分别拟合局部直线。仅在首抓选边和跟踪时启用。夹持判断、执行几何、动作网络、重抓、评分和预算都不变。7 个旧初态完成后锁定改版，再按原铺放分布预生成新初态。所有后续批次用同一开关，均从空爪开始。',
       grid(counts),
       '误报表示实际夹空却判断夹住，漏报表示实际夹住却判断夹空。相交列只作事后诊断。先统计真实夹住且判断正确，再分别要求直到闭合或整条轨迹都没有记录到相交。原验收规则不变。',
       grid(geom),
       '各格为原版与拟合版中位数，只用该指标两边都有记录的配对。法向是跟踪角误差，后面三列取闭合时所选被边两个采样位置的真实几何。最浅夹入为负表示有样点在夹口外。法向偏移需在 ±2 mm 内，夹入深度需在 0 至 12 mm 内，还需满足跨度与遮挡等条件。',
       f"新初态里，可以在两条轨迹上同时测量夹入深度的有 {depth['n']} 对。其中 {depth['higher']} 对最浅样点进入更深，{depth['lower']} 对更浅。先逐对相减再取中位数，变化为 {depth['delta']:+.3f} mm。最浅值仍为负的，原版有 {b['shallow']} 次，改版有 {a['shallow']} 次。这些数据用于解释首抓结果，没有改变评分标准。",
       f"对照真实夹持看网络调用次数，原版实际持被时调用占 {net('stock')}，拟合版占 {net('fit')}。这里的分母为网络调用步数，包括未下发的请求。每条轨迹的步数不同，不能将这个比例当作回合成功率。",
       f"新初态有 {extra['same_edge']}/{n} 对选中相同首抓边段。首抓新增 {ids(pairs['first']['gain'])}，失去 {ids(pairs['first']['loss'])}。整轮救回 {ids(pairs['passed']['gain'])}，变差 {ids(pairs['passed']['loss'])}。",
       '**看第一对出现首抓改善的初态。** [s92_0003 慢放](diagnosis/media/s92_0003.mp4) 中原版法向偏离 2.21 mm，改版 1.51 mm。两组闭合前都已相交，改版实际夹住后将右小腿覆盖降到 19.49%。重抓时一个样点仍在夹口外 5.34 mm，另一个偏离 10.71 mm。视觉把空爪判成夹住，S2 覆盖只回到 25.64%。',
       f"**也有阶段退步。** 新初态的 S1 合格新增 {ids(pairs['s1']['gain'])}，失去 {ids(pairs['s1']['loss'])}。例如 `s92_0009` 两版都夹住了，但改版首次相交从第 5076 步提前至第 1814 步，掀开后覆盖降到 {float(fall['S1_pct']):.2f}%，仍因未及时落稳失去 S1 合格。两版都没有通过整轮。",
       '下一步优先在开发集单独验证闭合时的夹持判断。先比较真实夹住与误报，再看有多少网络动作真正带着被子运动。保持物理门限，单列相交和单点绑定，避免将误判后的空爪动作当作推演收益。',
       '[逐对夹口和相交](closure_pairs.csv) · [逐回合记录](revision/episodes.csv) · [各批次](revision/batches.csv) · [同帧核验](revision/validation/ALIGNMENT.md) · [单项改动复核](REVISION.md)']

    z=events['counts']
    pending=events['unfinished']
    dt=s['capacity']
    intro='所有已执行的改版对照及对应原版均重新核验了服务器原始文件的字节数和 SHA-256。' if events['full_server_rehash'] else '本快照按已写入的完成凭据核验，收尾时再逐文件核对服务器原件。'
    end=['## 断点、复算和手工接续',
       f"补充验证已列入 {events['batch_count']} 批、{events['dispatched_placements']} 个初态。逐回合另有运行中 {z['active']}、待复核 {z['unmeasured']}、中断 {z['incomplete']}、未启动 {z['pending']}。批内尚未完成的初态为 {ids(pending)}。另有 {len(events['reserve'])} 个预生成初态尚未列入批次，不计入分母。",
       f"时间估计基于 {dt['sample']} 条闭环记录，平均 {dt['mean_s']:.1f} 秒，中位数 {dt['median_s']:.1f} 秒。派发每条新轨迹预留 {dt['bound_s']} 秒，两条均未执行时预留 {2*dt['bound_s']} 秒。{intro}",
       '队列 `M9-20261227T1439Z`，控制进程 1284，视觉服务 781。服务器按北京时间 07:40 复核、07:50 停派、07:57:30 强制收尾、08:00 截止。']
    if events['queue_closed']:
        end+=[f"队列退出记录为 {events['stopped']}。结束时剩余运行项为 0。[进度](progress.json) · [超时续跑测试](night/test.json) · [队列退出记录](night/ended.json) · [作业和日志](night/README.md)"]
    end+=[f"服务器原件根目录为 `{s['root']}`。正式结果在 `normal`、`disturb`，开发诊断在 `dev/m91`，改版在 `revision`。进度文件为根目录的 `progress.json` 和 `post_progress.json`。所有时间均按北京时间解释。",
       '[正式文件与哈希](evidence/server_files.csv.gz) · [分支文件与哈希](diagnosis/branch_files.csv) · [改版文件与哈希](revision/server_files.csv.gz) · [补充快照](revision/snapshot.json) · [晨报统计](closure_summary.json)',
       '本地复算可在仓库根目录运行以下命令，无需 GPU 或服务器模型权重。',
       '~~~bash\npython -B m9/summary9.py\npython -B m9/auditnight9.py\npython -B m9/sunrise9.py --check\npython -B m9/morning9.py --check\n~~~',
       f"**继续下一批。** 本次任务不会自动重启。本快照之后的首个待检查初态是 `{events['next_id']}`。北京时间 08:00 后如需继续，在服务器手工执行下列命令。它按现场回执先补最早缺项，最多 4 对，另写 `m9_20261227T1439Z_manual`，保留所有已完成的失败。",
       '~~~bash\n'+NEXT+'\n~~~']
    return '\n\n'.join(opening+part1+part2+part3+end)+'\n'

def build(base):
    v=read(base/'revision/summary.json')
    s=read(base/'revision/snapshot.json')
    b=read(base/'diagnosis/branch_summary.json')
    stages,main,env=formal(base)
    rr=csvrows(base/'revision/episodes.csv')
    pp=csvrows(base/'revision/pairs.csv')
    items,result=paired(v,rr,pp)
    observations,belief=classify(base,rr,pp)
    events=state(base,s,v)
    analysis=dict(formal=main,disturbance=env,diagnosis=b['counts'],revision=result,schedule=events,
        sha256={k:digest(base/k) for k in ('evidence/summary.json','evidence/SHA256SUMS','diagnosis/branch_summary.json',
            'diagnosis/funnel.json','revision/SHA256SUMS','revision/summary.json','revision/pairs.csv',
            'revision/episodes.csv','revision/snapshot.json','diagnosis/media/s92_0003.json')})
    return {'closure_pairs.csv':rows(items),'closure_belief.csv':rows(observations),'CLOSURE.md':belief,
            'closure_summary.json':json.dumps(analysis,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)+'\n',
            'morning_report.md':report(base,s,v,stages,main,b,result,events,items)}

def run(root,check):
    for k,value in build(root).items():
        p=root/k
        if not check:
            tmp=p.with_name(k+f'.{os.getpid()}.part')
            tmp.write_bytes(value.encode())
            tmp.replace(p)
        assert p.read_bytes()==value.encode(),k
        print(k,len(value.encode()),'verified')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    run(a.root,a.check)
