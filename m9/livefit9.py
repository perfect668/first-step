"""Small live tables for M9.2. No physics, no write in formal or trial folders."""
from pathlib import Path
from functools import lru_cache
import csv,io,math,os,time
from statistics import mean,median
from queue9 import NAME,atomic,stamp,DRAIN,HALT,END,lock
from common9 import Z,read,sha
from stream9 import MODES,BATCH,DEVS,matching
from variant9 import V,root,measurement,LOCK,FOLDERS,PRE
from diary9 import PRIMARY,clocktext

@lru_cache(None)
def row(p):return read(p)['row']

def capacity():
    elapsed=[row(p)['wall_s'] for p in (V/'measures').glob('*/*/*.json')]
    bound=max(100,math.ceil(max(elapsed)*1.22+15)) if elapsed else 135
    return dict(sample=len(elapsed),mean_s=round(mean(elapsed),2) if elapsed else 55.,
             median_s=round(median(elapsed),2) if elapsed else 55.,bound_s=bound)

def pairs(data):
    out=[]
    for c in FOLDERS:
        cases={(r['key'],r['mode']):r for r in data if r['test']==c}
        for key in sorted({k for k,m in cases}):
            if not all((key,m) in cases for m in MODES):continue
            b,f=(cases[key,m] for m in MODES)
            for name in ('initial','camera_start','mesh_start','seed','seal','S0_pct','S0_stable'):
                assert b[name]==f[name],(key,name)
            item=dict(test=c,key=key,batch=(int(key[4:])//BATCH+1 if c=='supplement' else 0),
                   seed=b['seed'],initial=b['initial'],rgb=b['camera_start'],estimate=b['mesh_start'])
            for name in ('first','est_first','S1_safe','rescan','second','S2_safe','passed'):
                item[name]=matching((b[name],f[name]))
                for a in [b,f]:item[a['mode']+'_'+name]=a[name]
            for a in [b,f]:
                for name in ('network','network_held','actual_stop','wall_s','receipt','pinch_edge','pinch_track_mid_mm',
                             'pinch_track_normal_deg','pinch_true_shallow_mm','pinch_true_max_offset_mm','pinch_truth_blocked'):
                    item[a['mode']+'_'+name]=a.get(name)
            out.append(item)
    return out

def summary(data,pairs_,cohort):
    rows=[r for r in data if r['test']==cohort]
    paired=[p for p in pairs_ if p['test']==cohort]
    groups={}
    for m in MODES:
        sub=[r for r in rows if r['mode']==m]
        groups[m]=dict(n=len(sub),**{k:sum(int(r[k] or 0) for r in sub) for k in
            ('first','est_first','first_false_pos','first_false_neg','S1_safe','rescan','second',
             'S2_safe','passed','network','network_held','observations','targets_checked')})
    return dict(complete=len(rows),physical_fail=sum(not r['passed'] for r in rows),pairs=len(paired),
        by_mode=groups,**{k+'_'+v:[p['key'] for p in paired if p[k]==v]
          for k in ('passed','first') for v in ('gain','loss','both_pass','both_fail')})

def submit_table(path,data):
    if not data:return
    fields=list(dict.fromkeys(k for r in data for k in r))
    s=io.StringIO()
    w=csv.DictWriter(s,fields,lineterminator='\n')
    w.writeheader();w.writerows(data)
    clocktext(path,s.getvalue())

def ledger(running):
    debt={};data=[]
    batches=sorted((V/'batches').glob('batch_*.json'))
    keys=[r['id'] for f in batches for r in read(f)['rows']]
    for cohort in FOLDERS:
        inc=dict(unmeasured=[],incomplete=[],pending=[],active=[])
        for k in (DEVS if cohort=='development' else keys):
            for m in MODES:
                p=root(cohort,k,m)
                name='/'.join((cohort,k,m))
                target=measurement(cohort,k,m)
                if target.is_file():data.append(row(target))
                elif name==running:inc['active'].append(name)
                elif (p/'complete.json').exists():inc['unmeasured'].append(name)
                elif p.exists():inc['incomplete'].append(name)
                else:inc['pending'].append(name)
        debt[cohort]=inc
    return data,debt,len(batches)

def report(info):
    d=read(Z/'dev/m91/diagnosis/branch_summary.json')['stages']
    fit=info['supplement'];base=info['development']
    lines=['# H1 掀被与盖回仿真实验晨报',
        f"北京时间 {info['now']}。队列 {NAME}，当前 {info['running'] or info['state']}。",
        f'[M9 正式提交 {PRIMARY[:7]}](https://github.com/perfect668/first-step/commit/{PRIMARY}) · [四组同屏](evidence/media/m9_00.mp4) · [重抓慢放](evidence/media/m9_17_reclose.mp4) · [复盘](review.html) · [逐初态](evidence/pairs.csv)',
        '正常、受扰各完成 80/80 回合、20/20 个四组齐全的初态。甲乙丙丁各为 0/20 整轮通过。每种条件下，丁对丙和乙对甲分别救回 0、变差 0。实际施扰 32/80。正式组物理失败 160，中断 0，未启动 0。',
        '正常组首抓真值 15/20，顶视 RGB 1/20。19 次夹空中有 13 次误报夹住。唯一夹住的初态在首次推演之前已有夹指相交。详见 [首个失败环节](dev/m91/diagnosis/FUNNEL.md)。',
        '## 开发诊断与单项改动',
        '开发集只替换选边和跟踪，实际首抓夹住 '+str(d['first']['RGB']['bound'])+' → '+str(d['first']['oracle']['bound'])+
        '（7 对），旧 S1 重抓 '+str(d['again']['RGB']['bound'])+' → '+str(d['again']['oracle']['bound'])+'（6 对）。[逐分支记录](dev/m91/diagnosis/BRANCHES.md)。',
        'M9.2 只在丙组首抓选边和跟踪时用当前单帧网格的 6 × 2 个材料点拟合局部坐标系。实际夹持、夹持估计、网络、门限、重抓及评分不变。以下显示已完成复核的闭环，开发集复用原版的 7 份记录。']
    line=['| 条件 | 回合 | 齐对 | 原版首抓 | 改版首抓 | 首抓新增 / 失去 | 原版整轮 | 改版整轮 | 整轮救回 / 变差 |','|---|---|---|---|---|---|---|---|---|']
    for title,e in [('开发',base),('补充',fit)]:
        a,b=(e['by_mode'][m] for m in MODES)
        ratio=lambda x,y:f"{x[y]}/{x['n']}"
        change=lambda y:f"{len(e[y+'_gain'])} / {len(e[y+'_loss'])}"
        line.append('| '+' | '.join(str(v) for v in [title,e['complete'],e['pairs'],ratio(a,'first'),
                    ratio(b,'first'),change('first'),ratio(a,'passed'),ratio(b,'passed'),change('passed')])+' |')
    lines+=['\n'.join(line),'[闭环记录](revision/live.csv) · [闭环配对](revision/pairs_live.csv) · [服务器状态](progress.json)',
        f"补充批次已派发 {info['batches']} 批。当前批次预计完成 {info['eta']}，新回合预留 {info['capacity']['bound_s']} 秒。已启动未结束、基础设施中断、未派发和等待复核分列于 post_progress.json。失败不会重跑。",
        '07:40 复核，07:50 停派，07:57:30 队列退出，08:00 截止。以下命令仅在本次队列需要恢复且仍在时间窗内时使用。',
        '~~~bash\n'+info['resume']+'\n~~~']
    return '\n\n'.join(lines)+'\n'

def write(running,issues,state):
    assert time.time()<END
    with lock(Z/'diary.lock'):
        a,debt,nb=ledger(running)
        b=pairs(a);cap=capacity()
        pending=sum(len(x['pending'])+len(x['active']) for x in debt.values())
        eta=stamp(time.time()+(cap['mean_s']+2)*pending) if pending else 'done'
        previous=read(Z/'post_progress.json')
        phase='supplement' if PRE.exists() else 'development'
        cmd='source first-step/m9/env9.sh && python "$N/queue9.py" add fit_$(date +%s) sim variant9.py 160 '+phase
        info=dict(now=stamp(),primary=PRIMARY,diagnosis=previous['diagnosis'],running=running,issues=issues,
            state=state,capacity=cap,batches=nb,eta=eta,debt=debt,resume=cmd,deadline=stamp(END),seal=sha(LOCK),
            **{name:summary(a,b,name) for name in FOLDERS})
        submit_table(V/'live.csv',a)
        submit_table(V/'pairs_live.csv',b)
        atomic(Z/'post_progress.json',info)
        clocktext(Z/'morning_report.md',report(info))
        return info
