"""Describe measured closure disagreements; never recompute a binding from a target.
Only complete observations on both sides are eligible. No simulation or controller import.
"""
import csv,io
from collections import Counter

COHORT={'normal':'正式正常','disturb':'正式受扰','branch':'开发诊断',
        'development':'开发闭环','supplement':'新初态'}
MODE={'C':'丙','D':'丁','RGB':'单帧','oracle':'真值定位','stock':'原版','fit':'拟合'}
STAGE={'first':'首抓','again':'重抓'}
def read(path):
    return list(csv.DictReader(io.StringIO(path.read_bytes().decode())))

def extract(row,source,mode,key,stage):
    def segment(p):
        prefix=p+'_'
        s=row[prefix+'spans']
        assert s in ('1','0')
        flags=[]
        if s=='1':
            d=[float(row[prefix+'depth_'+t+'_mm']) for t in ('minus','plus')]
            y=[float(row[prefix+'y_'+t+'_mm']) for t in ('minus','plus')]
            if min(d)<0:flags.append('shallow')
            if max(d)>12:flags.append('deep')
            if max(map(abs,y))>2:flags.append('off_axis')
            if row.get(prefix+'occluded')=='1':flags.append('occluded')
            measurements=[min(d),max(d),max(map(abs,y))]
        else:
            flags=['no_span'];measurements=[None,None,None]
        return {prefix+'checks':'+'.join(flags) or 'inside',
             prefix+'axis_span_mm':row[prefix+'span_mm'],prefix+'min_depth_mm':measurements[0],
             prefix+'max_depth_mm':measurements[1],prefix+'max_abs_y_mm':measurements[2]}
    actual=row['true_ids'].strip()
    seen=row['est_ids'].strip()
    method=row.get('true_method') or row['method']
    prediction=row['est_method']
    assert int(bool(actual))==int(row.get('actual',row.get('bound')))
    assert int(bool(seen))==int(row.get('estimated',row.get('predicted')))
    for ids,m in [(actual,method),(seen,prediction)]:
        assert len(ids.split())=={'linear_edge':2,'vertex':1}.get(m,0)
    same=actual==seen and method==prediction
    if actual:
        reason='miss' if not seen else 'exact' if same else 'wrong_ids'
    else:reason='false_hold' if seen else 'both_empty'
    assert int(actual==seen)==int(row['same_ids'])
    return dict(cohort=source,mode=mode,key=key,phase=stage,tick=row['close_tick'],
        edge=row['edge'],adjacent=row.get('next',row.get('adjacent')),
        actual=method,estimated=prediction,real_ids=actual,estimated_ids=seen,
        outcome=reason,**segment('true'),**segment('est'))

def measurements(base,rr,pp):
    rows=[]
    for r in read(base/'evidence/grips.csv'):
        if r['group'] in 'CD' and r['close_tick']:
            rows.append(extract(r,r['test'],r['group'],r['key'],'first' if r['grasp']=='1' else 'again'))
    for r in read(base/'diagnosis/branches.csv'):
        if r['close_tick']:rows.append(extract(r,'branch',r['mode'],r['key'],r['stage']))
    pairs={(a['test'],a['key']) for a in pp}
    for r in rr:
        if (r['test'],r['key']) not in pairs:continue
        for stage,pre in [('first','pinch_'),('again','regrip_')]:
            if not r.get(pre+'close_tick'):continue
            fields={k[len(pre):]:v for k,v in r.items() if k.startswith(pre)}
            rows.append(extract(fields,r['test'],r['mode'],r['key'],stage))
    assert len(rows)==len({(e['cohort'],e['key'],e['mode'],e['phase']) for e in rows})
    return rows

def classify(base,rr,pp):
    data=measurements(base,rr,pp)
    cells=[]
    for source,modes in [('normal',('C','D')),('disturb',('C','D')),('branch',('RGB','oracle')),
                         ('development',('stock','fit')),('supplement',('stock','fit'))]:
        for stage in STAGE:
            for m in modes:
                cases=[r for r in data if (r['cohort'],r['mode'],r['phase'])==(source,m,stage)]
                if not cases:continue
                counts=Counter(r['outcome'] for r in cases)
                held=sum(bool(r['real_ids']) for r in cases)
                assert held==sum(counts[k] for k in ('miss','wrong_ids','exact'))
                cells.append([COHORT[source],MODE[m],STAGE[stage],len(cases),held,
                        *[counts[k] for k in ('both_empty','false_hold','miss','wrong_ids','exact')]])
    truth=[e for e in data if e['mode']=='oracle' and e['real_ids']]
    judged=Counter(r['outcome'] for r in truth)
    assert judged=={'exact':1,'miss':9,'wrong_ids':1}
    missed=[e for e in truth if e['outcome']=='miss']
    assert sum('off_axis' in e['est_checks'] for e in missed)==7
    assert sum('shallow' in e['est_checks'] for e in missed)==1
    assert sum(e['est_checks']=='no_span' for e in missed)==2
    false=[e for e in data if e['mode']=='RGB' and e['outcome']=='false_hold']
    assert len(false)==7
    assert sum('shallow' in e['true_checks'] and e['phase']=='first' for e in false)==5
    assert sum('no_span' in e['true_checks'] and e['phase']=='again' for e in false)==2
    assert sum('off_axis' in e['true_checks'] for e in false)==4
    pairs=[e for e in data if e['outcome']=='wrong_ids']
    def table(head,body):
        return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [head,['---']*len(head),*body])
    def listed(key):
        return '、'.join(e['key']+' '+STAGE[e['phase']] for e in missed if key in e['est_checks'])
    def material(r,k):return '、'.join(r[k].split())
    match=next(e for e in truth if e['outcome']=='exact')
    assert match['phase']=='first' and match['key']=='ab03'
    doc=['# 夹住以后，视觉认对了哪些材料点',
        '[每一次闭合](closure_belief.csv) · [配对与相交](closure_pairs.csv) · [诊断实验](diagnosis/BRANCHES.md) · [夹口图](morning.html)',
        '**开发集将选边与跟踪换成真值后，11 次实际夹住中，闭合时的单帧判断只认对了 1 次完整材料编号。** 其余 9 次判断为空爪，1 次判断已夹住但认错了材料点。这里把是否夹住、抓到哪里分开核对。选边用真值的结果仅作诊断。',
        '## 闭合时的误差',
        f"漏判的 9 次中，7 次预测边段在至少一个取样位置的法向偏移超过 2 mm，分别为 {listed('off_axis')}。其中 ab02 首抓还存在夹入深度不足。剩下 2 次为 {listed('no_span')}，预测段未同时横跨两条取样线。",
        '保留原单帧定位时有 7 次夹空误报。5 次首抓均有真实样点在夹口之外，其中 4 次还超出法向范围。另外 2 次重抓的真实所选段都没跨过两个取样位置。相同的几何规则作用于两个不同的网格，可能得出相反的夹持判断。',
        '## 已闭合的次数与五类结果',
        table(['条件','组别','动作','闭合','真夹住','都为空','误报','漏报','编号错','编号对'],cells),
        '每一行最后五列之和等于闭合次数。未到达的阶段不进入这里的分母。编号对要求真实和估计都有绑定，材料编号、顺序和类型一致，不能据此推断局部偏移也一致。丙和丁的首抓来自相同初态和网络前动作，不能合并成两倍独立样本。开发原版首抓记录在改版对照中被复用，新初态只取完整配对。',
        '## 都判断夹住，但绑定点不同',
        table(['条件','组别','初态','动作','物理步','真实材料编号','估计材料编号'],
          [[COHORT[e['cohort']],MODE[e['mode']],e['key'],STAGE[e['phase']],e['tick'],
             material(e,'real_ids'),material(e,'estimated_ids')] for e in pairs]),
        '开发集的 ab05 重抓中，定位换成真值，实际抓到 1866 与 1867，视觉只认出 1864。受扰 m9_17 的丁组实际只绑定 1864，视觉则认为有 1864 和 1865 两个点。仅用“抓住了没有”评价夹持估计会漏掉这一类错误。',
        '## 如何复核',
        '`closure_belief.csv` 中 `true_checks`、`est_checks` 只解释所选边段。`no_span` 表示没有同时覆盖横向 −8 mm 与 +8 mm 的两条取样线，即使总跨度超过 16 mm 也可能偏向一侧。`shallow` 表示至少一处深度小于 0，`deep` 表示大于 12 mm，`off_axis` 表示法向偏离超过 2 mm。`occluded` 是被面遮挡。多项超限可同时存在。',
        '实际与估计的绑定编号直接来自各自闭合事件。原捕获器检查所有边界段，并允许在没有合格边段时回退到单点。几何越界描述的是选中边段的位置，不能单凭这两处样点重新计算完整的捕获结果。代码见 `belief9.py`，核验命令为 `python -B m9/sunrise9.py --check`。']
    return data,'\n\n'.join(doc)+'\n'
