"""Read-only M9.1 stage attribution over sealed M9 records. No control imports."""
from collections import Counter,defaultdict
from pathlib import Path
import json,csv,io,zipfile,hashlib,argparse
from summary9 import HERE,TESTS,GROUPS,readrows,match

CN=dict(zip(GROUPS,'甲乙丙丁'))
STEPS=dict(first='首抓',uncover='掀开',rescan='再次选边',second='第二次夹住',cover='盖回松手',final='最终验收')
CN_TEST=dict(normal='正常组',disturb='受扰组')
WINS=dict(both_pass='同成',both_fail='同败',gain='救回',loss='变差')
def unique(e):return '/'.join(e[k] for k in ('test','key','group'))
def count(s):return sum(bool(v) for v in s)
def missing(r,v):return int(v) if r else ''
def idkeys(e):return {k:e[k] for k in ('test','key','group')}
def table(cols,rows):return '\n'.join('|'+'|'.join(map(str,x))+'|' for x in [cols,['---']*len(cols),*rows])
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def detail(r,w,actions):
    closes=w['closes'];freed=w['freed'];scans=w['scans']
    last=int(r['last_tick'])
    held1=r['first']=='1';held2=r['second']=='1'
    reach=[True,len(closes)>=1 and (last>closes[0]['tick'] or held1),bool(scans),
           r['rescan']=='1',len(closes)>=2 and (last>closes[1]['tick'] or held2),bool(r['S2_tick'])]
    ok=[held1,len(freed)>0 and bool(freed[0]['ids']) and r['S1_target']=='1',
        r['rescan']=='1',held2,len(freed)==2 and bool(freed[1]['ids']) and r['S2_target']=='1',r['passed']=='1']
    assert all((not a) or b for a,b in zip(ok,reach))
    failed=next((k for k,v in zip(STEPS,ok) if not v),'pass')
    assert (failed=='pass')==bool(int(r['passed']))
    why=dict(first='未完成首抓闭合' if not closes else '首抓夹空',
        uncover='未完成掀开与撤离' if not r['S1_tick'] else 'S1 覆盖过高',
        rescan='没有可行的重抓点' if scans else '未到再次选边',
        second='未完成第二次闭合' if len(closes)<2 else '重抓夹空',
        cover='S2 覆盖过低' if r['S2_tick'] else ('松手后未到 S2' if len(freed)==2 else '未完成盖回松手'),
        final='验收附加条件',**{'pass':'通过'})
    def incident(state):
        bad=[]
        if r[state+'_stable']=='0':bad.append('unsettled')
        if r[state+'_target']=='0':bad.append('target')
        if int(r[state+'_face'] or 0):bad.append('face')
        if any(float(r[state+'_'+p+'_pct'] or 0)>10 for p in ('other_calf','right_thigh','left_thigh','trunk')):
            bad.append('exposure')
        return (state+'/'+'+'.join(bad)) if bad else None
    breach=[]
    for state in ('S0','S1','S2'):
        cause=incident(state)
        if cause:breach.append((int(r[state+'_tick']),cause))
    if r['first_hit']:breach.append((int(r['first_hit']),'intersection'))
    for i,e in enumerate(closes):
        if not e['ids']:breach.append((e['tick'],'empty'+str(i+1)))
    for item in scans:
        if not item['selected']:breach.append((item['tick'],'no_edge'))
    for e in w['stopped']:breach.append((e['tick'],'stop'))
    # The support record supplies the worst-gap tick only. Do not present it
    # as onset. This field stays separate from first dated rule failures.
    support=bool(int(r['penetration']))
    if support and not breach:breach.append((last,'undated_support_penetration'))
    assert bool(breach)==(r['passed']=='0'),(r,breach)
    t=min((e[0] for e in breach),default=None)
    causes=[e[1] for e in breach if e[0]==t]
    planned=r['group'] in 'BD'
    first=int(actions[0]['tick']) if actions else None
    nplan=sum(x['mppi_ms']!='' for x in actions)
    assert nplan==int(r['mppi'])==(len(actions) if planned else 0)
    assert len(actions)==int(r['network'])
    assert first is None or first==int(r['through_tick'])
    if first is None:assert r['passed']=='0'
    pre=t is not None and (first is None or t<first)
    if planned and not first:assert pre
    changed=sum(int(x['corrected']) for x in actions)
    assert changed==int(r['corrected'])
    carried=sum(int(x['held']) for x in actions)
    return dict(**idkeys(r),receipt=r['receipt'],task_first=failed,task_reason=why[failed],
        **{k:missing(a,b) for k,a,b in zip(STEPS,reach,ok)},closed1=int(bool(closes)),closed2=int(len(closes)==2),
        freed1=int(bool(freed)),freed2=int(len(freed)==2),S0_ok=r['S0_safe'],S1_ok=r['S1_safe'],S2_ok=r['S2_safe'],
        first_breach_tick=t if t is not None else '',first_breach='|'.join(causes),support_violation=int(support),
        first_network=first or '',empty_before_network=int(not held1),failed_before_network=int(pre),
        failed_before_mppi=missing(planned,pre),never_planned=missing(planned,not nplan),
        empty_before_mppi=missing(planned,not held1),network=len(actions),issued=int(r['issued']),
        carried=carried,planned=nplan,changed=changed,
        changed_while_held=sum(int(x['corrected']) and int(x['held']) for x in actions),
        fallback=int(r['fallback']),fatal=int(r['fatal']),last=last,stop_phase=r['last_phase'],
        actual_stop=' '.join(w['stopped'][0]['reason'].split()) if w['stopped'] else '',
        failure=r['failure'])

def summarize(a):
    out={}
    for t in TESTS:
        out[t]={}
        for g in GROUPS:
            subs=[r for r in a if r['test']==t and r['group']==g]
            stages={};still=subs[:]
            for k in STEPS:
                reached=count(r[k]!='' for r in subs)
                passed=count(r[k]==1 for r in subs)
                eligible=len(still)
                still=[r for r in still if r[k]==1]
                stages[k]=dict(reached=reached,passed=passed,prior_ok=eligible,through=len(still),lost=eligible-len(still))
            cause=Counter(r['task_first'] for r in subs)
            for k,v in stages.items():assert v['lost']==cause[k]
            assert len(still)==cause['pass']
            timed=Counter(r['first_breach'] or 'pass' for r in subs)
            steps={k:sum(r[k] for r in subs) for k in ('network','issued','carried','planned','changed',
                        'changed_while_held','fallback','fatal','empty_before_network','failed_before_network')}
            episodes={k:count(r[k] for r in subs) for k in steps}
            if g in 'BD':
                for k in ('failed_before_mppi','empty_before_mppi','never_planned'):episodes[k]=sum(r[k] for r in subs)
            out[t][g]=dict(n=len(subs),stages=stages,task_first=dict(cause),earliest_dated=dict(timed),
                              episodes=episodes,steps=steps)
    return out

def compare(pairs,a):
    grid={(r['test'],r['key'],r['group']):r for r in a}
    out=[]
    for r in pairs:
        if r['pair']!='D-C':continue
        t,k=r['test'],r['key']
        c,d=[grid[t,k,g] for g in 'CD']
        assert c['first_network']==d['first_network'] and c['first']==d['first']
        assert c['failed_before_network']==d['failed_before_network']
        out.append(dict(test=t,key=k,outcome=r['outcome'],same_through=r['through_tick'],first_bound=c['first'],
          before_first_call=d['failed_before_mppi'],neither=r['neither_net'],C_first=c['task_first'],D_first=d['task_first'],
          C_network=c['network'],D_network=d['network'],C_issued=c['issued'],D_issued=d['issued'],
          C_held=c['carried'],D_held=d['carried'],D_mppi=d['planned'],D_changed=d['changed'],
          D_held_changed=d['changed_while_held'],D_fallback=d['fallback'],D_rejected=d['fatal']))
    return out

def explain(s,a,pairs):
    lines=['# M9.1　首个失败环节','[逐轨迹记录](failure.csv) · [丙丁逐初态](visual_pairs.csv) · [机器可读汇总](funnel.json)',
        '从 M9 封存的事件和逐步动作重新计算。条件分开报告。甲乙读真值，丙丁读顶视 RGB。乙丁请求 MPPI。正常组与受扰组使用相同的一组初态。',
        '下表每格为通过数 / 实际到达数。首抓从空爪 S0 发起。掀开从第一次闭合后继续动作或确实夹住起算，要求真实松手并在 S1 达到右小腿覆盖目标。再次选边按实际扫描，选中后进入第二次抓取。盖回从第二次闭合后继续动作或确实夹住起算，要求真实松手并在 S2 达到覆盖目标。最终验收从到达 S2 起算，包含全程相交、穿透、运动、误露与各次落稳。误判后动作仍有到达记录。',
        '“首次未通过”按任务先后依次排除。这样每个失败只占一格。另按物理时钟列最早有记录的违规，以免掩盖先发生的落稳超限或相交。两种归类各看一个问题，不可相加。']
    for t in TESTS:
        rows=s[t]
        lines+=['## '+CN_TEST[t],table(['组别',*STEPS.values(),'整轮 / 全组'],[
             [CN[g]]+[f"{v['passed']}/{v['reached']}" if v['reached'] else '—' for v in item['stages'].values()]+
              [f"{item['task_first'].get('pass',0)}/{item['n']}"] for g,item in rows.items()])]
        lines+=['### 首次未通过的任务环节',table(['组别',*STEPS.values(),'通过'],[
             [CN[g]]+[v['lost'] for v in item['stages'].values()]+[item['task_first'].get('pass',0)] for g,item in rows.items()])]
        lines+=['### 首次网络或推演之前',table(['组别','首抓已失败','最早已违规','未调用网络','启动 MPPI','实际修正回合','修正时曾真持被的回合'],[
            [CN[g],q['empty_before_network'],q['failed_before_network'],v['n']-q['network'],q['planned'] if g in 'BD' else '—',
              q['changed'] if g in 'BD' else '—',q['changed_while_held'] if g in 'BD' else '—']
            for g,v in rows.items() for q in [v['episodes']]])]
        lines.append('乙丁的首个网络时刻即首次请求 MPPI 的时刻。未调用时若已失败也归入介入前。甲丙只按网络首次调用计。首抓失败、违规和未调用三列可能重叠。误判夹住仍可触发后续网络与推演。')
        lines.append(table(['组别','网络步','实际下发','真持被时调用','MPPI 步','修正步','真持被时修正','回退步','拒绝步'],[
            [CN[g]]+[q[k] for k in ('network','issued','carried','planned','changed','changed_while_held','fallback','fatal')]
            for g,v in rows.items() for q in [v['steps']]]))
        lines+=['### 丁对丙',table(['初态','结果','已在介入前失败','丙网络','丁网络','丁 MPPI','丁实际修正','丁真持被修正'],[
            [v['key'],WINS[v['outcome']]+(' *' if v['neither'] else ''),'是' if v['before_first_call'] else '否',
              v['C_network'],v['D_network'],v['D_mppi'],v['D_changed'],v['D_held_changed']] for v in pairs if v['test']==t]),
            '星号表示两组均未进入网络，不能据此评价推演效果。改变空爪轨迹不能证明改善持被动作。']
    lines.append('逐轨迹表保留原评分原因、控制器实际终止原因、末步与首次违规时钟。若同一时刻出现多个问题，一并保留。支撑体记录若只有最坏间隙时刻则另列。')
    return '\n\n'.join(lines)+'\n'

def pack(folder):
    eps=readrows(folder/'episodes.csv')
    assert len(eps)==160
    acts=defaultdict(list)
    for r in readrows(folder/'actions.csv.gz'):acts[unique(r)].append(r)
    a=[]
    with zipfile.ZipFile(folder/'witness.zip') as z:
        for r in eps:
            n=unique(r)
            assert hashlib.sha256(z.read(n+'/complete.json')).hexdigest()==r['receipt']
            a.append(detail(r,json.loads(z.read(n+'/witness.json')),acts[n]))
    s=summarize(a)
    pairs=compare(match(eps),a)
    assert len(pairs)==40
    assert all(v['n']==20 for rows in s.values() for v in rows.values())
    files={'FUNNEL.md':explain(s,a,pairs),'funnel.json':json.dumps(dict(stats=s,sources={k:digest(folder/k) for k in
       ('episodes.csv','actions.csv.gz','witness.zip','pairs.csv','freeze.json')}),indent=2,ensure_ascii=False)+'\n'}
    for name,rows in [('failure.csv',a),('visual_pairs.csv',pairs)]:
        f=io.StringIO()
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
        files[name]=f.getvalue()
    return files,s

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,default=HERE/'evidence')
    p.add_argument('--output',type=Path,default=HERE/'diagnosis')
    p.add_argument('--build',action='store_true')
    x=p.parse_args()
    if x.output.resolve().is_relative_to(x.input.resolve()):raise ValueError('output must be separate from formal evidence')
    data,s=pack(x.input)
    for k,v in data.items():
        f=x.output/k
        if x.build:
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_bytes(v.encode('utf8'))
        assert f.read_bytes()==v.encode('utf8')
    for t in TESTS:
        for g,u in s[t].items():print(t,g,u['task_first'],u['earliest_dated'],u['episodes']['failed_before_network'])
