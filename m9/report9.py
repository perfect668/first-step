"""Generate the formal result tables without touching trajectories or training data."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse,hashlib,json,math,zipfile
from summary9 import HERE,readrows,summary,TESTS,GROUPS,PAIRS,COLS,distribution

CN=dict(zip(GROUPS,'甲乙丙丁'))
TEST={'normal':'正常组','disturb':'受扰组'}
CMP={'gain':'救回','loss':'变差','both_pass':'同成','both_fail':'同败'}
QUAL=['first','S1_target','S1_safe','rescan','second','S2_target','S2_safe','passed']
TITLE=['首抓','掀开目标','S1 合格','选边','重抓','盖回目标','S2 合格','整轮']
def n(x,d=2):return '—' if x is None or x=='' else f'{float(x):.{d}f}'
def rate(a,b):return f'{a}/{b}' if b else '—'
def pctl(v,d=2):return '—' if not v['n'] else n(v['median'],d)+' / '+n(v['p95'],d)
def summarize(xs,d=2):return pctl(distribution(xs),d)
def kin(comp):return CN[comp[0]]+'对'+CN[comp[2]]
def ids(keys):return '、'.join(k[-2:] for k in keys) or '无'
def arm(g):return CN[g]+' '+g
def name(r):return arm(r['group'])+' '+r['key'][-2:]
def describe(c):return '，'.join(f'{k} × {c[k]}' for k in sorted(c)) or '无'
def equivalent(a,b):
    return '同成' if a and b else '转败' if a else '转成' if b else '同败'

class Text:
    def __init__(self):self.lines=[]
    def add(self,line=''):self.lines.extend([line,''])
    def table(self,labels,data):
        data=list(data)
        if not data:return
        def row(xs):
            assert len(xs)==len(labels)
            return '| '+' | '.join(str(x).replace('|','/').replace('\n',' ') for x in xs)+' |'
        self.lines.extend([row(labels),row(['---']+['---:']*(len(labels)-1))])
        self.lines.extend(row(r) for r in data)
        self.lines.append('')
    def write(self,f):f.write_text('\n'.join(self.lines).strip()+'\n',encoding='utf8',newline='\n')

def paired(s,a,rows,pairs,t):
    b=a['groups']
    s.add('### 阶段和完整配对')
    s.add('第一张表用各组全部完成回合为分母。第二张表只用实际到达该检查点的回合为分母。未到达时记为 “—”。两种口径都保留失败轨迹。')
    for den in ('all','reached'):
        s.table(['组别' if den=='all' else '到达后',*TITLE],([arm(g)]+[rate(v['stages'][k]['success'],v['stages'][k][den])
                           for k in QUAL] for g,v in b.items()))
    s.add('目标只比较右小腿覆盖。状态合格另查该时刻落稳、头面和四个保护区。整轮另查真实两抓两放、贯穿全程的相交与穿透、运动限制等。选边指脚端重抓有可行候选，重抓分母取实际完成第二次闭合的回合。')
    pairs_t={(p['key'],p['pair']):p for p in pairs if p['test']==t}
    s.table(['比较','配对数','救回或转成','变差','同成','同败','均无网络','转成编号','转败编号'],
        ([kin(k),v['n'],*[len(v[z]) for z in COLS],v['neither'],ids(v['gain']),ids(v['loss'])] for k,v in a['pairs'].items()))
    by={(r['key'],r['group']):r for r in rows}
    keys=sorted({r['key'] for r in rows})
    show=[]
    for k in keys:
        row=[k]
        for g in GROUPS:
            r=by.get((k,g))
            row.append('—' if not r else ('通过' if int(r['passed']) else '失败'))
        for x in PAIRS:
            rec=pairs_t.get((k,x))
            if rec:
                label=CMP[rec['outcome']]
                if x in ('C-A','D-B') and label=='救回':label='转成'
                if x in ('D-C','B-A') and rec['neither_net']:label+=' *'
                row.append(label)
            else:row.append('—')
        show.append(row)
    s.table(['初态','甲','乙','丙','丁',*[kin(x) for x in PAIRS]],show)
    s.add('“*” 表示甲乙或丙丁在该对中都没有进入网络阶段，整轮胜负无法说明 MPPI 效果。丁对丙与乙对甲只改变是否使用推演。丙对甲与丁对乙只改变感知。编号均指 m9_00 至 m9_19。')
    s.add('### 推演在哪些阶段改变了结果')
    stage_rows=[]
    for comp in ('D-C','B-A'):
        cases=[k for k in keys if (k,comp[0]) in by and (k,comp[2]) in by]
        if not cases:continue
        for col,title in zip(QUAL,TITLE):
            movement={k:(by[k,comp[2]][col],by[k,comp[0]][col]) for k in cases}
            diff=lambda before,after:[k for k,p in movement.items() if p==(before,after)]
            up=diff('0','1');new=diff('','1')
            down=diff('1','0');lost=diff('1','')
            nup=len(up)+len(new);ndown=len(down)+len(lost)
            if col=='passed':
                assert nup==len(a['pairs'][comp]['gain']) and ndown==len(a['pairs'][comp]['loss'])
            stage_rows.append([kin(comp),title,nup,ndown,nup-ndown,ids(up),ids(new),ids(down),ids(lost)])
    s.table(['对照','阶段','新增','损失','净变化','未过→通过','未到→通过','通过→未过','通过→未到'],stage_rows)
    s.add('最后四列列出初态编号。同一行区分两组都到达后的判定变化和能否到达的变化。阶段进步可能随后又失败。只有最后的整轮通过变化才计为推演救回或弄差。')
    out=[]
    for comp in ('C-A','D-B'):
        for k,title in zip(['first','S1_safe','rescan','second','S2_safe','passed'],['首抓','S1 合格','找到重抓点','重抓','S2 合格','整轮']):
            items=[(by[u,comp[2]][k]=='1',by[u,comp[0]][k]=='1') for u in keys
                   if (u,comp[0]) in by and (u,comp[2]) in by]
            old,new=sum(x for x,_ in items),sum(y for _,y in items)
            if items:out.append([kin(comp),title,old,new,sum(x and not y for x,y in items),sum(y and not x for x,y in items),
                         n(100*(new-old)/len(items),1)])
    s.add('### 从真值换成单帧 RGB')
    s.table(['切换','判据','真值通过','视觉通过','失去','新增','净变化 pp'],out)
    s.add('这里按同一初态和整组分母计算边际变化。未进入后段也无法通过该判据，因此各行的损失不能相加。实际进入阶段后的条件比例见上表。')

def inspect(s,a,eps,observed,cmd,grips):
    b=a['groups']
    s.add('### 夹持和视觉')
    for grasp,label in [(1,'首抓'),(2,'重抓')]:
        sub=[]
        for g,d in b.items():
            v=d['closures'][str(grasp)];f=v['matrix']
            if v['scanned']:
                sub.append([arm(g),v['scanned'],v['selected'],v['blocked_truth'],v['entry_hit'],v['closed'],
                        f['tp'],f['tn'],f['fp'],f['fn']])
        s.table([label,'扫描','选中','真值受阻','进入相交','闭合','抓住判有','夹空判空','夹空判有','抓住判空'],sub)
    s.add('“真值受阻”指用当时的真实几何复查所选候选。“进入相交”指进入过程在执行记录里确有相交。前者是一项几何测试，后者按实际路径计数。两者可能重叠。')
    s.table(['闭合','中点距离 mm','法向夹角 °','深度绝对误差 mm','法向绝对误差 mm'],
       ([arm(g)+' / '+str(i),*[summarize([abs(float(x[k])) for x in grips if x['group']==g and int(x['grasp'])==i and x.get(k)])
           for k in ['close_mid_mm','close_normal_deg','depth_error_mm','normal_error_mm']]]
           for g in 'CD' if g in b for i in (1,2) if b[g]['closures'][str(i)]['closed']))
    sub=[]
    for g in 'CD':
        if g not in b:continue
        sel=[x for x in observed if x['group']==g]
        sub.append([arm(g),len(sel),*[summarize([x[k] for x in sel]) for k in ('raw_mm','used_mm','used64_mm','correction_mm')],
            sum(int(x['self_crossings'] or 0)>0 for x in sel)])
    s.table(['组别','取图','原始估计 mm','使用网格 mm','64 点 mm','平均修正 mm','仍有自交的帧'],sub)
    s.add('上两表每格的连续量为中位数 / P95。被面误差先对每帧各材料点的三维距离取算术平均，再按帧汇总。真值用于事后评分。')
    s.add('### 网络和 MPPI 的实际执行')
    rows=[]
    for g,v in b.items():
        z=v['epochs'];h=v['steps']
        rows.append([arm(g),z['network'],h['network'],v['actual_held_queries'],z['mppi'],h['mppi'],z['corrected'],h['corrected'],
              h['fallback'],h['network']-h['issued'],h['fatal'],v['hits'],v['unstable']])
    s.table(['组别','网络回合','网络步','真持被步','推演回合','推演步','修正回合','修正步','回退步','未下发','规划拒绝','相交回合','超时回合'],rows)
    s.add('真实持被步按每次网络调用时的物理绑定计数。推演请求可能在先验失败时终止。修正只计确实下发且与网络输出不同的动作。网络步包括最后拒绝下发的尝试。回退与失败拒绝分开计数。')
    rows=[]
    for g in 'BD':
        if g not in b:continue
        v=b[g];h=v['steps'];r=v['errors']
        seq=[u for u in cmd if u['group']==g]
        if not seq:continue
        rows.append([arm(g),h['mppi_usable'],h['solver_fails'],pctl(r['correction_mm'],4),pctl(r['frame_mm']),
                     pctl(r['next_mm']),pctl(r['next64_mm']),pctl(r['next_abs_calf_pp'])])
        blocks=[]
        for ok in [1,0]:
            z=[u for u in seq if u['issued']==str(ok) and (u['reason'] or not ok)]
            blocks.append(describe(Counter(u['reason'] or 'IK' for u in z)))
        s.add(arm(g)+' 的下发回退为 '+blocks[0]+'。未下发的原因为 '+blocks[1]+'。')
    s.table(['推演','完整先验步','求解错误条次','修正 mm','当步误差 mm','下一步 mm','下一步 64 点 mm','下一步覆盖差 pp'],rows)
    s.add('连续量为中位数 / P95。误差针对选中的第一步推演与下一次实际执行状态，回退时用原动作的第一步。求解错误按各步、各候选、先验与混合轨迹分别计次，可能多于实际控制步。初始估计误差和动力学误差都会影响下一步误差。')
    holding=[]
    for g in 'BD':
        for flag in ('1','0'):
            x=[r for r in cmd if r['group']==g and r['held']==flag]
            if not x:continue
            measured=[r for r in x if r.get('next_mm')]
            holding.append([arm(g),'实际持被' if flag=='1' else '实际空爪',len({r['key'] for r in x}),len(x),
                sum(int(r['corrected']) for r in x),sum(int(r['fallback']) for r in x),sum(int(r['fatal']) for r in x),
                len(measured),summarize([r['correction_mm'] for r in x],4),
                summarize([r['frame_mm'] for r in measured]),summarize([r['next_mm'] for r in measured])])
    s.table(['组别','实际状态','回合','请求步','修正步','回退','拒绝','可比步','修正 mm','当步误差 mm','下一步误差 mm'],holding)
    s.add('同一回合可在两次夹取后进入不同的实际状态，因此回合数可能重叠。误差列只取有下一步配对值的时刻。空爪时的推演不能回答怎样改善真正持被时的控制。')
    s.add('### 提前松手与最终验收')
    affected=[r for r in eps if int(r['distinct_checks'])]
    def cause(r):
        x,y=r['trigger_tick'],r['truth_trigger_tick']
        if not int(r['x_reached']):return '未到位置'
        if not x and not y:return '都未越线'
        if not x:return '观测漏触发'
        if not y:return '仅观测越线'
        if x==y:return '同刻'
        return ('提前 ' if int(x)<int(y) else '晚 ')+str(abs(int(x)-int(y)))+' 步'
    if not affected:s.add('没有轨迹进入铺盖检查，无法评估提前松手。')
    s.table(['回合','检查数','观测首次','真值首次','比较','松手方式','松手步','S2 覆盖 %','S2 合格'],
       ([name(r),r['distinct_checks'],r['trigger_tick'] or '—',r['truth_trigger_tick'] or '—',cause(r),
         {'phase_end':'阶段结束','threshold':'达到阈值','':'中止'}[r['release_mode']],r['release_tick'] or '—',
         n(r['S2_pct']),{'0':'否','1':'是','':'—'}[r['S2_safe']]] for r in affected))
    s.add('检查按物理步去重。提前松手需同时满足 x > 690 mm 与覆盖率 ≥ 98.7%。真值首次只在实际存在的观测窗口中回查，提前松手后不假设未来。松手步记录开始张开的命令时刻，下一物理步起解除约束。最终 S2 覆盖线为 90%。')

def pinch_modes(s,folder,t,grips):
    selected=[r for r in grips if r['test']==t and r.get('actual','')!='']
    items=[];special=[];stats=[]
    with zipfile.ZipFile(folder/'witness.zip') as bank:
        for r in selected:
            rel='/'.join([r[k] for k in ('test','key','group')])
            proof=json.loads(bank.read(rel+'/witness.json'))
            i=int(r['grasp'])-1
            hit=proof['closes'][i]
            est=proof['estimated_closes'][i]
            assert hit['method']==r['true_method'] and est['method']==r['est_method']
            assert ' '.join(map(str,hit['ids']))==r['true_ids'] and ' '.join(map(str,est['ids']))==r['est_ids']
            values=[-1000*p[2] for p in hit['samples_m']]
            actual=hit['method']
            if actual=='vertex':
                assert len(values)==1
                special.append([name(r),i+1,r['close_tick'],r['true_ids'],n(values[0],3),
                    n(hit['samples_m'][0][1]*1000,3),r['est_ids'] or '空','边' if est['method']=='linear_edge' else '点' if est['ids'] else '空'])
            if actual=='linear_edge':
                assert len(values)==2
                assert abs(abs(hit['samples_m'][0][0]-hit['samples_m'][1][0])-.016)<1.e-8
            items.append((r['group'],i,actual,est['method'],
                     hit['ids']!=est['ids'] and bool(hit['ids']) and bool(est['ids']),min(values) if len(values)==2 else None))
    for g in GROUPS:
        for i in (0,1):
            use=[r for r in items if r[0]==g and r[1]==i]
            if not use:continue
            stats.append([arm(g),i+1,len(use),*[sum(r[2]==mode for r in use) for mode in ('linear_edge','vertex','empty')],
                sum(r[2]=='vertex' and r[3]=='linear_edge' for r in use),sum(r[4] for r in use),summarize([r[5] for r in use],3)])
    s.add('### 夹口内的实际约束')
    s.table(['组别','第几抓','闭合','双点边抓','单顶点','空爪','单点估作双点','均判有但材料点不同','双点中较浅值 mm'],stats)
    s.add('按真实闭合事件计数。双点在同一条材料边上横向相距 16 mm，最后一列给两点较浅值的中位数 / P95。单顶点按原有退路计为抓住。几何绑定没有测量摩擦、真实夹力或织物强度，无法推断抗滑脱或破损风险。')
    if special:
        s.table(['实际单点回合','第几抓','物理步','材料点','夹入深度 mm','法向偏移 mm','估计点','估计方式'],special)

def alignment(s,folder,t):
    if not (folder/'alignment.csv').exists():return
    pairs=[r for r in readrows(folder/'alignment.csv') if r['test']==t]
    if not pairs:return
    s.add('### 首抓时夹口内的两处样点')
    rows=[]
    for label,kind in [('甲乙实际','truth'),('丙丁估计','estimate'),('丙丁实际','observed')]:
        x=[r for r in pairs if r[kind+'_margin_mm']!='']
        count=lambda k:sum(int(r[kind+'_'+k]) for r in x)
        values=lambda k:[float(r[kind+'_'+k]) for r in x]
        rows.append([label,rate(len(x),len(pairs)),*[count(k) for k in ('too_shallow','too_deep','off_axis')],
                     sum(int(r[kind+'_off_axis'])*int(r[kind+'_too_shallow']) for r in x),
                     *[n(distribution(values(k))['median'],3) for k in ('shallow_mm','deep_mm','off_mm','margin_mm')]])
    s.table(['读取位置','两点均可测','浅于入口','深于上限','法向越界','过浅且越界','最浅点 mm','最深点 mm','法向最大偏移 mm','余量 mm'],rows)
    s.add('甲乙、丙丁分别逐项比对首抓记录，每个初态每种感知只计一次。检查所选材料边在夹口横向 ±8 mm 的两个样点。后四列为中位数。余量取到入口、深度上限和两侧法向边界距离的最小值。负值代表至少一个条件不满足。实际绑定还要查遮挡、歧义和单点退路。[逐初态余量](evidence/alignment.csv)。')
    if t=='normal':s.add('![视觉估计与真实被边相对夹口的位置](evidence/alignment.png)')

def rulebook(s,eps,states,contacts):
    s.add('### 独立验收项')
    bad=sorted({e['key'] for e in eps if e['S0_stable']=='0'})
    s.add('自然落被结束时未通过落稳检查的初态编号为 '+ids(bad)+'。同一初态的四组共用相同的初始几何和速度。该检查只影响评分，控制器不知道结果。')
    rows=[];cnt=[]
    for g in GROUPS:
        sel=[r for r in eps if r['group']==g]
        if not sel:continue
        un=[]
        for key in ['S0','S1','S2']:
            st=[r for r in states if r['group']==g and r['state']==key]
            count=sum(r['stable']=='0' for r in st)
            un.append(rate(count,len(st)))
            if st:cnt.append([arm(g),key,len(st),count,*[sum(z in v['over_limit'].split() for v in st) for z in
                ('rms_mm_s','rms_extent_mm','max_extent_mm')],summarize([r['max_extent_mm'] for r in st])])
        rows.append([arm(g),*un,sum(int(r['hit_pairs'])>0 for r in sel),sum(int(r['penetration'])>0 for r in sel),
            sum(any(int(r[k+'_face'] or 0)>0 for k in ('S0','S1','S2')) for r in sel),
            sum(any(float(r[k+'_'+z+'_pct'] or 0)>10 for k in ('S1','S2') for z in
                      ('other_calf','right_thigh','left_thigh','trunk')) for r in sel),
            sum(r['S1_safe']==r['S2_safe']=='1' and r['passed']=='0' for r in sel)])
    s.table(['组别','S0 未稳','S1 未稳','S2 未稳','相交','穿透','头面','误露超限','两终态合格但整轮失败'],rows)
    s.table(['组别','状态','到达','未稳','速度超限','位移范围均方根超限','单点范围超限','最大范围 mm'],cnt)
    s.add('各项可以同时发生，不能相加。每个状态取最后 61 个时刻，覆盖 0.5 秒。速度均方根 ≤ 10 mm/s、各点位移范围的均方根 ≤ 1.5 mm、单点最大范围 ≤ 7.5 mm，三项同时满足才算落稳。最后一列为中位数 / P95。')
    by={}
    for row in contacts:
        for phase,n0 in json.loads(row['phase_counts']).items():
            k=row['group'],row['parts'],phase
            cases,num=by.setdefault(k,(set(),0))
            cases.add(row['key'])
            by[k]=cases,num+n0
    if by:
        s.table(['组别','相交部件','发生阶段','回合数','部件对累计物理步','编号'],
           ([arm(g),parts,phase,len(cases),num,ids(sorted(cases))]
           for (g,parts,phase),(cases,num) in sorted(by.items())))
    s.add('[逐状态窗口](evidence/stability.csv) · [相交部件及阶段](evidence/intersections.csv) · [逐回合限位、跟踪与穿透](evidence/audit.csv)。相交表按部件对计数，同一物理步可能涉及多个部件。')

def times(s,a,eps):
    b=a['groups']
    s.add('### 墙钟耗时')
    s.table(['组别','顶视渲染','视觉估计','几何处理','动作网络','MPPI','IK','取观测至下发','完整周期'],
        ([arm(g)]+[pctl(u['time'][k],2) for k in ('render_ms','vision_ms','geometry_ms','network_ms','mppi_ms','ik_ms',
                          'wall_to_action_ms','cycle_ms')] for g,u in b.items()))
    s.add('本表为毫秒，中位数 / P95。渲染与单帧估计取实际请求时刻。其余取执行世界的网络步。完整周期从观测开始至 5 步物理执行返回，包含进程通信和首次初始化等开销，子项有重叠。IK 仅统计真正进入逆解的尝试。')
    rows=[]
    for g,u in b.items():
        q=[r for r in eps if r['group']==g]
        wall=sum(float(r['wall_s']) for r in q)
        sim=sum(float(r['sim_s']) for r in q)
        h=u['time']
        rows.append([arm(g),h['cycle_ms']['n'],n(1000/h['cycle_ms']['mean'],2) if h['cycle_ms']['mean'] else '—',
            pctl(h['sim_s']),pctl(h['unscored_s']),pctl(h['post_s']),pctl(h['wall_s']),n(sim/wall,3)])
    s.table(['组别','完整周期数','控制步/墙钟秒','S0 后仿真 s','运行 s','评分与存档 s','总墙钟 s','总仿真/墙钟'],rows)
    s.add('网络控制速率以完整周期的平均耗时取倒数。仿真控制为 24 Hz，每控制步推进 1/24 仿真秒。每回合的仿真时长从 S0 计，运行墙钟还包括程序初始化和自然落被。总墙钟不含独立 CPU 补渲染、排队和上传。整组仿真/墙钟是两种时长总和之比。')

def disturbance(s,folder,stats):
    data=readrows(folder/'impact.csv')
    s.add('## 同组配对的扰动效应')
    by=stats['impact']
    s.add('每一行用自身无扰轨迹作为参照。人为推动仅在执行世界实际首抓成立且完成 8 步 to_knee 后生效。脚端 1863 至 1868 号材料点对应的推面沿 +Z 前进 50 mm，持续 30 个物理步即 0.25 秒。推面只有向上作用力。实际被边位移另测。')
    s.table(['组别','已配','施扰','完整 30 步','未到进度','到达但无持被','转成','转败','转成编号','转败编号'],
       ([arm(g),r['total'],r['applied'],r['full'],r['stopped'],r['no_effective_pinch'],len(r['gain']),len(r['loss']),ids(r['gain']),
         ids(r['loss'])] for g,r in by.items()))
    s.table(['组别','被边额外升高 mm','施扰结束偏差 mm','峰值偏差 mm','全网格均差 mm','超过 10 mm 累计 s','最长连续 s','区间末截尾'],
        ([arm(g),*[pctl(r['delta'][k]) for k in ['hem_extra_z_mm','hem_error_at_end_mm','peak_hem_mm','mean_mesh_mm',
               'held_gt10_s','longest_gt10_s']],r['censored']] for g,r in by.items()))
    s.table(['组别','末端峰值偏差 mm','覆盖绝对差 pp','S1 差 pp','S2 差 pp','下一步误差增量 mm'],
       ([arm(g),*[pctl(r['delta'][k]) for k in ['peak_hand_mm','mae_calf_pp','S1_delta_pp','S2_delta_pp','extra_pred_mm']]]
         for g,r in by.items()))
    s.add('两表仅汇总施扰回合，每格为中位数 / P95。各回合先按共有的物理步对齐，计算 6 个材料点各自的三维距离后取平均。若在共同终点仍超 10 mm，持续时间只代表已观测到的下限。升高为扰动结束时沿 +Z 的配对增量。S1、S2 差只比较两边均有该状态的回合。下一步误差比较同物理步、同阶段、同局部步号且均有预测的样本，正号表示误差变大。')
    for g in GROUPS:
        selected=[r for r in data if r['group']==g]
        if not selected:continue
        ok=[r['key'] for r in selected if int(r['applied'])]
        stopped=[r['key'] for r in selected if r['status']=='stopped_before_progress']
        missed=[r['key'] for r in selected if r['status']=='no_actual_pinch']
        s.add(arm(g)+' 施扰编号为 '+ids(ok)+'。未到进度为 '+ids(stopped)+'。到达但没有实际夹持为 '+ids(missed)+'。')
    affected=sum(int(r['applied']) for r in data)
    verified=sum(int(r['same_trajectory']) for r in data if not int(r['applied']))
    assert len(data)==affected+verified
    s.add(f'对 {affected} 条施扰轨迹核对了推力开始前的被面、关节、夹口、末端、材料绑定和阶段。另有 {verified} 条没有施扰，120 Hz 被面、关节、夹口与时钟和同组正常轨迹相同。详见 [逐对差异](evidence/impact.csv)。')

def generate(folder,output,partial=False):
    stats,pairs=summary(folder,partial)
    assert stats==json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    eps,observed,cmd,grips,cameras=(readrows(folder/f) for f in ['episodes.csv','observations.csv.gz','actions.csv.gz','grips.csv','capture.csv'])
    states=readrows(folder/'stability.csv')
    contacts=readrows(folder/'intersections.csv')
    s=Text()
    s.add('# M9　四组对照复算表'+('（阶段性记录）' if partial else ''))
    s.add('甲为真值加网络，乙为真值加网络与 MPPI。丙为单帧顶视 RGB 加网络，丁为单帧顶视 RGB 加网络与 MPPI。正常条件与受扰条件分别汇总。全部从空爪自然落被开始。')
    s.add('[正常组](#正常组) · [受扰组](#受扰组) · [同组扰动对照](#同组配对的扰动效应) · [逐回合](evidence/episodes.csv) · [完整配对](evidence/pairs.csv) · [指标定义](PROTOCOL.md) · [复算程序](report9.py)')
    for t in TESTS:
        sub=lambda arr:[r for r in arr if r['test']==t]
        e=sub(eps)
        if not e:continue
        s.add('## '+TEST[t])
        paired(s,stats[t],e,pairs,t)
        inspect(s,stats[t],e,sub(observed),sub(cmd),sub(grips))
        pinch_modes(s,folder,t,grips)
        alignment(s,folder,t)
        rulebook(s,e,sub(states),sub(contacts))
        times(s,stats[t],e)
    if 'impact' in stats:disturbance(s,folder,stats)
    total=sum(int(x['n']) for x in cameras)
    img=sum(int(x['live_matched']) for x in cameras)
    meta=json.loads((folder/'archive.json').read_text('utf8'))
    s.add('## 证据范围')
    s.add(f'共有 {len(eps)} 条完成收据、{len(cmd):,} 次动作网络调用、{len(observed):,} 次被面观测。{len(cameras)} 条双相机索引覆盖 {total:,} 个控制时刻，每个时刻有两路 RGB 和两路深度。{img:,} 次在线顶视 RGB 已在编码前逐帧比对。诊断块按相同完整输入去重后共 {meta["stored_rgbd_blocks"]:,} 个。')
    s.add('相机补渲染与控制隔离。归档中的 H.264 仅用于展示。[服务器清单](evidence/server_files.csv.gz)列出 '+str(meta['entries'])+' 个大文件和源记录的位置、大小与哈希。[外部模型及标定](evidence/archive.json)含绝对路径。')
    s.write(output)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path,nargs='?',default=HERE/'evidence')
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--out',type=Path,default=HERE/'RESULTS.md')
    opt=parser.parse_args()
    generate(opt.folder,opt.out,opt.partial)
