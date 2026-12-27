"""Atomic, advisory progress. All counts come from completed receipts."""
from pathlib import Path
from collections import defaultdict
from statistics import median
import time,sys
from common9 import N,Z,read,sha
from queue9 import atomic,stamp,NAME,END,HALT,DRAIN,REVIEW,lock
from branch9 import ROOT,MODES,path,jobs,SOURCE
PRIMARY='054ec5d5ff8ef7cadfef71fd67bf8176fb1c9c59'

def clocktext(p,v):
    tmp=p.with_suffix('.tmp')
    tmp.write_bytes(v.encode())
    tmp.replace(p)

def diagnosis():
    rows=[];times=defaultdict(list);pending=[];active=[]
    for c in jobs('all'):
        stage,key,mode=c
        p=path(*c)
        if not (p/'complete.json').is_file():
            (active if p.exists() else pending).append('/'.join(c))
            continue
        d=read(p/'complete.json')
        closed=d['result']['closed']
        ok=int(len(closed)>int(stage=='again') and bool(closed[int(stage=='again')]))
        times[stage,mode].append(d['wall_s'])
        rows.append(dict(stage=stage,key=key,mode=mode,bound=ok,wall_s=round(d['wall_s'],2),
                  existing=not p.is_relative_to(ROOT),receipt=sha(p/'complete.json'),path=str(p.relative_to(Z))))
    outcomes={}
    for stage in ('first','again'):
        group={}
        for mode in MODES:
            subset=[r['bound'] for r in rows if r['stage']==stage and r['mode']==mode]
            group[mode]=[sum(subset),len(subset)]
        outcomes[stage]=group
    eta=0
    for r in pending+active:
        stage,_,mode=r.split('/')
        t=times[stage,mode]
        eta+=median(t)+1 if t else (85 if stage=='again' else 42)
    return dict(complete=len(rows),total=26,not_started=pending,incomplete=active,counts=outcomes,
              eta=stamp(time.time()+eta) if eta else 'done',done=rows)

def update(running=None,issues=()):
    with lock(Z/'diary.lock'):
        assert time.time()<END
        detail=diagnosis()
        atomic(ROOT/'ledger.json',detail)
        summary={k:v for k,v in detail.items() if k!='done'}
        state=dict(now=stamp(),primary=PRIMARY,diagnosis=summary,running=running,issues=issues,
                deadline=stamp(END))
        lines=['# H1 顶视单帧掀被和盖回实验晨报',
         f"北京时间 {state['now']}。本次队列 {NAME}。正式结果已封存，M9.1 开发集诊断完成 {detail['complete']} / 26 个分支。",
         f'[正式提交 {PRIMARY[:7]}](https://github.com/perfect668/first-step/commit/{PRIMARY}) · [四组同屏](evidence/media/m9_00.mp4) · [重抓慢放](evidence/media/m9_17_reclose.mp4) · [复盘页](review.html) · [逐初态配对](evidence/pairs.csv)',
         '| 条件 | 回合 | 四组齐 | 甲 | 乙 | 丙 | 丁 | 丁救回 / 变差 | 乙救回 / 变差 |\n|---|---|---|---|---|---|---|---|---|\n| 正常 | 80/80 | 20/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0 / 0 | 0 / 0 |\n| 受扰 | 80/80 | 20/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0 / 0 | 0 / 0 |',
         '甲乙采用真值，丙丁使用顶视单帧，乙丁请求 MPPI。正式组 160 回合均完成，物理失败 160，中断 0，未启动 0。受扰组实际推动 32 回合，其余 48 回合未到有效扰动条件。',
         '单帧组每 20 次首抓只有 1 次真实夹持，另 19 次夹空中有 13 次误判为夹住。真正夹住的一轮在首次推演之前已有夹指相交。详见 [首个失败环节](dev/m91/diagnosis/FUNNEL.md)。',
         '## M9.1 开发集诊断','以实际绑定为准。真值仅用于这段选边与跟踪。两个分支均在闭合时重新用 RGB 判断。未进入某个环节的回合保留缺失值。']
        for stage,label in [('first','从 S0 首抓'),('again','从旧 S1 重抓')]:
            c=detail['counts'][stage]
            lines.append(label+'，'+'，'.join(f"{name} {c[mode][0]}/{c[mode][1]}" for mode,name in
                [('RGB','单帧'),('oracle','真值替换')])+'。')
        lines+=[f"正在执行 {running or '等待或核验'}。根据各类已完成分支用时估计，全部诊断完成时间 {detail['eta']}。缺项和每条耗时见 [诊断进度](dev/m91/ledger.json)。",
             '07:40 复核，07:50 停派仿真，07:57:30 退出队列，08:00 截止。任务失败不会重跑。已完成的四条开发视觉轨迹直接复用。']
        if issues:lines.append('待检查的基础设施异常 '+str(issues))
        lines.append('若本次队列仍在运行而诊断中断，在工作区用新的作业名继续未完成分支。')
        lines.append('~~~bash\nsource first-step/m9/env9.sh\npython "$N/queue9.py" add replay_$(date +%s) sim branch9.py 140 all\n~~~')
        state['resume']='source first-step/m9/env9.sh && python "$N/queue9.py" add replay_$(date +%s) sim branch9.py 140 all'
        atomic(Z/'post_progress.json',state)
        clocktext(Z/'morning_report.md','\n\n'.join(lines)+'\n')
if __name__=='__main__':update()
