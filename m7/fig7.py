"""Training and closed-loop charts from the frozen experiment records."""
import csv,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from replay import font
from common7 import root,read,dump,load,STAGES,REMOVE,table
from measure7 import stats

NAVY,BLUE,TEAL,PURPLE,MUTED,LINE,BG,RED = '#162f43','#375f96','#007869','#7846a7','#486378','#d8e2e9','#f3f7f9','#a73d2b'
COLORS = (BLUE,TEAL,PURPLE)
NAMES = ('行为克隆','在线纠偏后','去掉被面点')
PHASE = ('向膝侧掀起','向床内翻折','放低被边','向脚侧展开','盖回小腿','末段放低')


class Canvas:
    def __init__(self,w,h):
        self.im = Image.new('RGB',(2*w,2*h),BG)
        self.d = ImageDraw.Draw(self.im)
        self.size = w,h

    def text(self,x,y,s,px=22,color=NAVY,bold=False,anchor='lm'):
        self.d.text((2*x,2*y),s,font=font(2*px,bold),anchor=anchor,fill=color)

    def line(self,points,color=LINE,width=2):
        self.d.line([(2*x,2*y) for x,y in points],fill=color,width=2*width,joint='curve')

    def dot(self,x,y,r,color,filled=True):
        self.d.ellipse((2*(x-r),2*(y-r),2*(x+r),2*(y+r)),outline=color,fill=color if filled else 'white',width=5)

    def block(self,x0,y0,x1,y1,color='white',r=9):
        self.d.rounded_rectangle(tuple(2*a for a in (x0,y0,x1,y1)),radius=r*2,fill=color)

    def save(self,p):
        self.im.resize(self.size,Image.Resampling.LANCZOS).save(p,optimize=True)


def rows(p):
    with p.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def draw_curves(o,rev,best):
    training = [o/'training'/m['name'] for m in best]
    curves = [rows(p/'curve.csv') for p in training]
    c = Canvas(1800,1160)
    c.text(46,50,'动作学习    /    训练过程与验证误差',36,NAVY,True)
    c.text(1750,52,'M7     ·     512 / 256 / 128     ·     Smooth L1',22,MUTED,True,'rm')
    for i,m in enumerate(best):
        x = 55+i*565
        c.line([(x,119),(x+55,119)],COLORS[i],4)
        c.dot(x+28,119,7,COLORS[i])
        c.text(x+72,118,NAMES[i]+f"   ·   选用第 {m['step']:,} 步",23,COLORS[i],True)
    end = max(int(a[-1]['step']) for a in curves)
    for idx,(field,title,unit) in enumerate([('loss','训练损失','Smooth L1'),('validation_mm','验证位移误差','mm')]):
        x0,y0 = 30+idx*885,163
        c.block(x0,y0,x0+855,647)
        c.text(x0+27,201,title,27,NAVY,True)
        c.text(x0+823,202,unit+'    /    对数坐标',20,MUTED,False,'rm')
        xx,yy,w,h = x0+125,258,687,300
        all_y = [float(y[field]) for u in curves for y in u]
        low = math.floor(min(map(math.log10,all_y))/.5)*.5
        high = math.ceil(max(map(math.log10,all_y))/.5)*.5
        if high==low:
            high += .5
        X = lambda z:xx+z/end*w
        Y = lambda v:yy+h*(high-math.log10(v))/(high-low)
        stride = 1.0 if high-low>2.5 else .5
        for e in np.arange(low,high+.001,stride):
            y = Y(10**e)
            c.line([(xx,y),(xx+w,y)],LINE,1)
            c.text(xx-15,y,f'{10**e:.2g}',18,MUTED,False,'rm')
        for val in np.linspace(0,end,6):
            x = X(val)
            c.text(x,584,f'{val:,.0f}',18,MUTED,False,'mm')
        c.text(xx+w/2,619,'训练步',19,MUTED,False,'mm')
        for i,source in enumerate(curves):
            data = [(X(int(r['step'])),Y(float(r[field]))) for r in source]
            c.line(data,COLORS[i],2)
            selected = next(j for j,r in enumerate(source) if int(r['step'])==best[i]['step'])
            c.dot(*data[selected],7,COLORS[i],False)
    c.block(30,666,1770,1071)
    c.text(58,707,'验证集逐段位移误差',27,NAVY,True)
    c.text(1728,708,'平均三维距离    /    mm',21,MUTED,False,'rm')
    maximum = max(m['val_error_mm'].get(p,0) for m in best for p in STAGES)*1.18
    n = load(rev/'development/validation.npz')['phase']
    for i,p in enumerate(STAGES):
        x = 176+i*288
        count = int((n==p).sum())
        c.text(x,984,PHASE[i],21,NAVY,True,'mm')
        c.text(x,1026,p+f'    n = {count}',19,MUTED,False,'mm')
        if not count:
            c.text(x,863,'无验证样本',21,MUTED,True,'mm')
        for j,item in enumerate(best):
            err = item['val_error_mm'].get(p)
            if err is None:
                continue
            z = x+(j-1)*78
            y = 944-170*err/maximum
            c.block(z-21,y,z+21,944,COLORS[j],3)
            c.text(z,y-19,f'{err:.3f}',18,COLORS[j],True,'mm')
        if i!=5:
            c.line([(x+144,774),(x+144,1044)],LINE,1)
    c.line([(62,946),(1736,946)],LINE,2)
    c.text(42,1114,'每 50 步记录一次。空心圆为闭环选中的权重。验证误差在有教师命令的控制时刻计算。',21,MUTED)
    c.save(rev/'training.png')


def summary(o,rev):
    frozen = read(o/'freeze.json')
    bc = read(o/'training/bc/choice.json')['best']
    best = [bc,frozen['selected'],frozen['ablation']]
    draw_curves(o,rev,best)
    validation = rows(rev/'development/validation.csv')
    selected = []
    metrics = []
    for item in best:
        name = item['name']
        trials = [r for r in validation if r['training']==name and r['selected']=='True']
        assert len(trials)==4
        selected.extend(trials)
        for m in rows(o/'training'/name/'metrics.csv'):
            if int(m['step'])==item['step']:
                metrics.append(dict(training=name,**m))
    table(rev/'validation_selected.csv',selected)
    table(rev/'errors.csv',metrics)
    c = Canvas(1690,945)
    c.text(46,51,'同一验证集    /    闭环执行',35,NAVY,True)
    c.text(1643,54,'每列一个独立初态    ·    共 4 组',22,MUTED,True,'rm')
    for j,key in enumerate(read(o/'dataset.json')['validation']):
        c.text(440+347*j,125,key.upper(),25,MUTED,True,'mm')
    from film7 import FAIL
    for i,m in enumerate(best):
        col = COLORS[i]
        v = m['validation']
        y = 169+i*234
        c.block(27,y,1663,y+213)
        c.text(51,y+44,NAMES[i],26,col,True)
        c.text(51,y+106,f"{v['passed']} / 4  通过",27,NAVY,True)
        c.text(51,y+162,f"夹空   {v['empty']} / 4",21,MUTED)
        for j,r in enumerate(selected[i*4:(i+1)*4]):
            x = 282+347*j
            c.line([(x-16,y+24),(x-16,y+186)],LINE,1)
            ok = r['passed']=='True'
            c.text(x+12,y+43,'通过' if ok else FAIL[r['first_failure']],23,TEAL if ok else RED,True)
            number = lambda key:('—' if not r.get(key) else f'{float(r[key]):.2%}')
            c.text(x+12,y+101,'掀开 '+number('S1')+'    盖回 '+number('S2'),18,NAVY)
            margin = r.get('margin_mm')
            c.text(x+12,y+156,'二次余量  '+(f'{float(margin):+.3f} mm' if margin else '—'),19,MUTED)
    c.text(35,900,'未通过时标注首次失败。即使最终覆盖达标，发生相交的回合仍计失败。',21,MUTED)
    c.save(rev/'validation.png')


if __name__=='__main__':
    summary(root(),root()/'bundle/m7/evidence')
