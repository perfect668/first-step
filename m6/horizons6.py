"""Render all paired interventions as a standalone, reproducible SVG."""
import json
from itertools import groupby
from pathlib import Path
from xml.sax.saxutils import escape

Y = {'standard':'0 mm', 'minus20':'−20 mm', 'plus20':'+20 mm',
     'minus10':'−10 mm', 'plus10':'+10 mm'}


def gains(r):
    # Positive means more target points uncovered at S1, recovered at S2,
    # or fewer percentage points of unintended exposure in either phase.
    def delta(a,b,scale):
        a,b = r.get(a),r.get(b)
        return None if a is None or b is None else (a-b)*scale
    k = 9400 if r['state']=='S1' else -9400
    target = [delta(a,b,k) for a,b in (
        ('single_rule_C','single_mppi_C'),
        ('rule_first_at_forecast_C','mppi_first_at_forecast_C'),
        ('rule_first_settled','mppi_first_settled'))]
    loss = [delta(a,b,100) for a,b in (
        ('single_rule_max_loss','single_mppi_max_loss'),
        ('rule_first_at_forecast_max_loss','mppi_first_at_forecast_max_loss'),
        ('rule_first_max_loss','mppi_first_max_loss'))]
    return [round(x) if x is not None else None for x in target]+loss


def cell_text(v,digits):
    if v is None:
        return '—'
    if not v:
        return '0'
    if digits and abs(v)<.0005:
        return ('+' if v>0 else '−')+'<0.001'
    return f'{v:+.{digits}f}'.replace('-','−')


def chart(rows):
    ordered = sorted(rows,key=lambda r:(r['state'],list(Y).index(r['case']),r['tick']))
    groups = [list(g) for _,g in groupby(ordered,key=lambda r:(r['state'],r['case']))]
    step = 37
    height = 278+len(ordered)*step+len(groups)*14
    ink,dim,green,rust = '#102f44','#4b6171','#006d60','#ad371b'
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1110 {height}" '
         f'width="1110" height="{height}" role="img" aria-labelledby="title desc">',
         '<title id="title">临近松爪时只改一步的预测与实测</title>',
         '<desc id="desc">每一行以 B 组同一个状态为起点，后续均按规则执行。正数为改善，负数为变差。</desc>',
         '<g font-family="Inter,Segoe UI,Microsoft YaHei,Noto Sans CJK SC,PingFang SC,sans-serif" '
         'style="font-variant-numeric:tabular-nums">']
    def box(x,y,w,h,color,rad=0):
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{color}"/>')
    def text(x,y,title,size=18,color=ink,weight=400,anchor='middle'):
        s.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
                 f'font-size="{size}" font-weight="{weight}">{escape(str(title))}</text>')
    box(0,0,1110,height,'#ffffff')
    text(25,42,'临近松爪，改动第一步后发生了什么？',29,ink,700,'start')
    text(25,78,'从同一状态出发，比较加权首步与规则首步，随后都用规则。',19,dim,400,'start')
    for x,label,color,tint in [(824,'+ 改善',green,'#d8f2eb'),(955,'− 变差',rust,'#ffe7db')]:
        box(x,32,117,39,tint,8)
        text(x+58,58,label,19,color,650)
    box(18,101,1074,82,'#edf3f6',8)
    text(87,136,'初态',18,dim,600)
    text(87,165,'动作',18,dim,600)
    text(202,136,'起点',18,dim,600)
    text(202,165,'物理步',17,dim)
    text(461,132,'掀开多露出 / 盖回多覆盖的点数',20,ink,650)
    text(881,132,'四区最大误露减少值 · 百分点',20,ink,650)
    xs = (329,461,593,749,881,1013)
    for x,h in zip(xs,('25 步预测','25 步实测','落稳实测')*2):
        text(x,165,h,17,dim,550)
    y = 196
    flags = 0
    for group in groups:
        row = group[0]
        h = len(group)*step-3
        box(19,y,127,h,'#e4f0f6' if row['state']=='S1' else '#f2ecfb',6)
        text(82,y+h/2-6,Y[row['case']],20,ink,650)
        text(82,y+h/2+23,'S1 掀开' if row['state']=='S1' else 'S2 盖回',17,dim)
        for r in group:
            bad = r.get('rule_first_reason') or r.get('mppi_first_reason')
            flags += int(bool(bad))
            text(201,y+24,'R−'+str(abs(r['offset']))+('*' if bad else ''),18,rust if bad else ink,500)
            for i,(x,v) in enumerate(zip(xs,gains(r))):
                tint,fg = ('#f1f4f6',dim)
                if v:
                    strong = abs(round(v,3))>=(25 if i<3 else .10)
                    tint,fg = ((('#c8ede4' if strong else '#e9f7f2'),green) if v>0 else
                               (('#ffd9c7' if strong else '#fff1ea'),rust))
                box(x-64,y,128,step-3,tint,4)
                text(x,y+24,cell_text(v,0 if i<3 else 3),19,fg,650 if i%3==2 else 450)
            y += step
        y += 14
    text(24,y+16,'R 为正式 B 组松爪步。预测和同期实测均从各行起点算 25 步。相邻行共享此前动作。',17,dim,400,'start')
    note = '深色表示图中绝对变化达到 25 个点或 0.10 个百分点。'
    note += '  * 表示存在未通过的分支，详见记录。' if flags else '  这组事后分支没有参与在线决策。'
    text(24,y+48,note,17,dim,400,'start')
    s.append('</g></svg>')
    return '\n'.join(s)+'\n'


if __name__=='__main__':
    import sys
    folder = Path(sys.argv[1])
    rows = json.loads((folder/'report.json').read_text(encoding='utf8'))['branches']
    (folder/'horizons.svg').write_bytes(chart(rows).encode('utf8'))
