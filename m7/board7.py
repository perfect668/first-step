"""Single-page summary. A row is always one independent blanket placement."""
from common7 import read,root
from fig7 import Canvas,rows,LINE,NAVY,TEAL,MUTED,RED,COLORS
from film7 import FAIL,TITLE


def board(e):
    summary = read(e/'report.json')
    results = rows(e/'results.csv')
    spans = rows(e/'intersection_spans.csv')
    keys = read(e/'freeze.json')['keys']
    count,n = summary['attempted'],summary['paired']
    assert len(results)==3*len(keys)==18
    c = Canvas(1730,1070)
    c.text(39,51,'H1 掀被与盖回',39,NAVY,True)
    c.text(347,54,'同一初态下的三组独立执行',25,MUTED)
    c.text(1691,53,f'{count} 组初态    /    {n} 组可配对    /    18 次执行',23,MUTED,True,'rm')
    c.line([(36,98),(1692,98)],LINE)
    c.text(42,143,'初态',24,NAVY,True)
    c.text(42,191,'X、Y 偏移',20,MUTED)
    c.text(42,234,'单位 mm',19,MUTED)
    for j,g in enumerate('ABC'):
        x = 223+j*495
        allr,paired = summary['all'][g],summary['matched'][g]
        c.text(x+4,142,g+'   '+TITLE[j],29,COLORS[j],True)
        c.text(x+461,142,f"{allr['passed']} / {count}  通过",26,NAVY,True,'rm')
        c.text(x+4,189,f"配对通过 {paired['passed']}/{n}     二次夹住 {allr['grabbed2']}/{count}     相交 {allr['collision']}/{count}",19,MUTED)
        c.text(x+4,233,'掀开后 S1',20,NAVY,True)
        c.text(x+136,233,'盖回后 S2',20,NAVY,True)
        c.text(x+290,233,'整轮 / 首次失败',20,NAVY,True)
    def bar(x,y,s,low):
        if s=='':
            c.text(x,y,'—',24,MUTED)
            return
        ratio = float(s)
        ok = ratio<=.2 if low else ratio>=.9
        c.text(x,y,f'{100*ratio:.2f}%',22,NAVY,True)
        c.line([(x+1,y+27),(x+107,y+27)],LINE,7)
        if ratio>0:
            c.line([(x+1,y+27),(x+1+106*ratio,y+27)],TEAL if ok else RED,7)
        mark = x+1+106*(.2 if low else .9)
        c.line([(mark,y+19),(mark,y+35)],NAVY,2)
    for i,k in enumerate(keys):
        top = 257+i*111
        c.block(30,top,1698,top+101)
        for j,g in enumerate('ABC'):
            r, = [r for r in results if r['case']==k and r['group']==g]
            x = 223+j*495
            if j==0:
                c.text(44,top+32,k.upper(),25,NAVY,True)
                c.text(44,top+68,f"{float(r['x_mm']):+.2f}, {float(r['y_mm']):+.2f}",19,MUTED)
            c.line([(x-13,top+17),(x-13,top+84)],LINE)
            bar(x+4,top+36,r.get('S1',''),True)
            bar(x+136,top+36,r.get('S2',''),False)
            code = r.get('first_failure','')
            ok = r['passed']=='True'
            label = '通过' if ok else FAIL[code]
            if code=='robot_collision':
                contact = next(v for v in spans if v['case']==k and v['group']==g)
                label = dict(shell='与被面相交',manikin='与假人相交',
                             rail='与护栏相交',bed_cad='与床相交').get(contact['object_link'],label)
                if contact['robot_link'].startswith('AR5') and contact['object_link'].startswith('AR5'):
                    label = '右臂自碰'
            c.text(x+290,top+32,label,20 if len(label)>7 else 22,TEAL if ok else RED,True)
            margin = r.get('margin_mm','')
            note = ('余量 '+f'{float(margin):+.3f} mm') if margin else (
                '无双点余量' if r['closed2']=='True' else '未二次闭合')
            c.text(x+290,top+69,note,18,MUTED)
    c.text(41,960,'横条表示右小腿覆盖率，短线是阈值。掀开后须 ≤20%，盖回后须 ≥90%。没有对应状态时留空。',22,NAVY,True)
    c.text(41,1001,'通过还要求其他四区各自误露 ≤10%、头面无遮挡、两次有效抓放且通过干涉等检查。相交按回合计，余量取第二次闭合的几何余量。',20,MUTED)
    c.text(41,1040,'B 与 C 使用同一模型。网络只控制夹住被子后的六段平移，抓点选择、开合与撤回沿用共享逻辑。',20,MUTED)
    c.text(1685,1040,'SILR × EnJade     /     M7',19,MUTED,True,'rm')
    c.save(e/'comparison.png')


if __name__=='__main__':
    board(root()/'bundle/m7/evidence')
