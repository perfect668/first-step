"""Fast live table. Full independent measurement and verification follow separately."""
from pathlib import Path
from time import time
from datetime import datetime, timezone, timedelta
from statistics import mean
import json,os,csv
from common9 import Z,KEYS,ARMS,TESTS,PROTECT,read
from queue9 import stamp,atomic,NAME,END,DRAIN

CN=dict(zip(ARMS,'甲乙丙丁'))
TITLES=dict(normal='正常组',disturb='受扰组')
SCENE=['key','group','test']
def write(p,content):
    p.parent.mkdir(parents=True,exist_ok=True)
    part=p.with_name(p.name+f'.{os.getpid()}.tmp')
    part.write_text(content,encoding='utf-8')
    part.replace(p)

def basic(p):
    g=p.name
    c=read(p/'complete.json')
    r=c['result']
    assert r['name']==g
    observer=read(p/'observer.json')
    obs=[e for e in observer if e['event']=='estimated_close']
    scores=read(p/'scores.json')
    net=read(p/'timing.json')
    scans=[e for e in observer if e['event']=='rescan']
    push=read(p/'push.json')
    phases=[e for e in read(p/'events.json') if e['event']=='stage']
    hits=read(p/'audit.json')['hits']
    geometry=read(p/'support.json')
    states=read(p/'states.json')
    data=dict(key=p.parent.name,group=g,test=p.parent.parent.name,completed=1,
        first=int(bool(r['closed'][0])) if r['closed'] else None,
        est_first=int(bool(obs[0]['ids'])) if obs else None,
        rescan=int(scans[0]['selected'] is not None) if scans else None,
        second=int(bool(r['closed'][1])) if len(r['closed'])==2 else None,
        est_second=int(bool(obs[1]['ids'])) if len(obs)==2 else None,
        releases=r['released'],last_tick=r['last'],last_phase=phases[-1]['phase'] if phases else 'S0',
        network=len(net),mppi=sum(t.get('mppi_ms') is not None for t in net),
        hit_pairs=len(hits),penetration=int(any(u['inside_frames'] for u in geometry.values())),
        passed=int(r['passed']),failure=' | '.join(' '.join(v.split()) for v in r['reasons']),
        first_reason=' '.join(r['reasons'][0].split()) if r['reasons'] else '',
        push_reached=int(push['at_progress']),pushed=int(push['initiated']),push_ticks=len(push['trace']),
        wall_s=c['wall_s'],post_s=c['post_s'],unscored_s=c['execution_s'],sim_s=(r['last']-1440)/120.)
    for key in ('S0','S1','S2'):
        sc=scores.get(key)
        ok=None
        if sc:
            f=sc['right_calf']['fraction']
            ok=int(f<=.20 if key=='S1' else f>=.90)
        data[key+'_tick']=states[key]['tick'] if sc else None
        data[key+'_pct']=100*f if sc else None
        data[key+'_stable']=int(states[key]['stable']) if sc else None
        data[key+'_target']=ok
        data[key+'_face']=sc['face']['covered'] if sc else None
        for zone in PROTECT:
            e=sc[zone]['exposed'] if sc else None
            data[key+'_'+zone+'_pct']=None if e is None else e*100
        data[key+'_safe']=int(bool(ok) and states[key]['stable'] and not sc['face']['covered']
            and all((sc[z]['exposed'] or 0)<=.10 for z in PROTECT)) if sc else None
    return data

def saved(root=Z):
    return [basic(root/t/k/g) for t in TESTS for k in KEYS for g in ARMS
            if (root/t/k/g/'complete.json').is_file()]

def pairing(rows,t):
    by={(r['key'],r['group']):r for r in rows if r['test']==t}
    pairs=[]
    for key in KEYS:
        for old,new in ('CD','AB','AC','BD'):
            a=by.get((key,old));b=by.get((key,new))
            if a is None or b is None:continue
            flag=('both_fail','gain','loss','both_pass')[2*a['passed']+b['passed']]
            pairs.append(dict(test=t,key=key,pair=new+'-'+old,before=a['passed'],after=b['passed'],
                outcome=flag,before_net=a['network'],after_net=b['network'],before_mppi=a['mppi'],
                after_mppi=b['mppi'],neither_net=int(not a['network'] and not b['network']),
                before_failure=a['first_reason'],after_failure=b['first_reason']))
    return pairs

def csvfile(path,data):
    if not data:return
    import io
    f=io.StringIO()
    out=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(data)
    write(path,f.getvalue())

def update(current=None,errors=None):
    data=saved()
    pairs=[r for t in TESTS for r in pairing(data,t)]
    csvfile(Z/'episodes_live.csv',data)
    csvfile(Z/'pairs_live.csv',pairs)
    secs={g:[r['wall_s'] for r in data if r['group']==g] for g in ARMS}
    guess=dict(A=66,B=235,C=35,D=70)
    times={g:(sum(secs[g])+guess[g]*max(0,3-len(secs[g])))/max(3,len(secs[g])) for g in ARMS}
    final=sum((40-len(secs[g]))*(times[g]+2) for g in ARMS)
    normal=sum((20-sum(r['test']=='normal' and r['group']==g for r in data))*(times[g]+2) for g in ARMS)
    n={t:sum(x['test']==t for x in data) for t in TESTS}
    full={t:sum(sum(x['test']==t and x['key']==k for x in data)==4 for k in KEYS) for t in TESTS}
    correct={t:[sum(r['passed'] for r in data if r['test']==t and r['group']==g) for g in ARMS] for t in TESTS}
    meta=dict(updated=stamp(),completed=n,quartets=full,passes=correct,current=current,
        interrupted=errors or [],count=len(data),eta_normal=stamp(time()+normal) if normal else 'done',
        eta_all=stamp(time()+final) if final else 'done',mean_s={k:round(v,1) for k,v in times.items()})
    atomic(Z/'summary_progress.json',meta)
    if (Z/'report_sealed').exists():return meta
    lines=['# H1 单帧视觉闭环实验晨报','',f"北京时间 {stamp()}。队列 {NAME}。正式组已完成 {len(data)}/160，当前任务 {current or '等待下一项'}。",
           '', '正常组和受扰组分别统计。甲、乙使用真值，丙、丁只看当前顶视 RGB，乙、丁使用 MPPI。','',
           '| 条件 | 已完成 | 四组齐全 | 甲 | 乙 | 丙 | 丁 | 丁救回 / 变差 | 乙救回 / 变差 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for t in TESTS:
        cells=[TITLES[t],f'{n[t]}/80',f'{full[t]}/20']
        for g in ARMS:
            d=[r for r in data if r['test']==t and r['group']==g]
            cells.append(str(sum(r['passed'] for r in d))+'/'+str(len(d)) if d else '待运行')
        for code in ('D-C','B-A'):
            a=[r for r in pairs if r['test']==t and r['pair']==code]
            cells.append(str(sum(r['outcome']=='gain' for r in a))+' / '+str(sum(r['outcome']=='loss' for r in a)) if a else '待配对')
        lines.append('| '+' | '.join(cells)+' |')
    lines+=['','当前成功率仅以已完成回合为分母。表中空缺与进程中断均不计作物理失败。','',
            f"正常组预计完成时间为 {meta['eta_normal']}，两组预计完成时间为 {meta['eta_all']}。按各组已完成耗时估算，少于 3 次时保留开发估值。",
            '', '同一目录中的 episodes_live.csv、pairs_live.csv 和 progress.json 随完成记录更新。',
            f"07:40 复核，07:50 停派仿真，07:57:30 队列停止作业，08:00 截止。未完成记录为 {errors or '无'}。",
            '', '在工作区运行以下命令检查并恢复队列。已完成回合将跳过。','',
            '```bash','bash first-step/m9/resume9.sh','```','']
    write(Z/'morning_report.md','\n'.join(lines))
    return meta
