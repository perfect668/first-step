"""Publication of measured values. No fitting, rendering of new inputs or selection."""
import argparse,math
from art8 import *
from common8 import rows,read,load,A,Counter,defaultdict,dump
W=1800
SEA,BLUE=TRUTH,EST
TINT='#edfaf6'
GRAY='#667e96'
GOLD='#d49036'
RUST='#b6442d'
SOFT='#fff0e8'
SLATE='#3e546e'
LILAC='#786caa'

def match(table,**where):
    x=[r for r in table if all(r[k]==str(v) for k,v in where.items())]
    assert len(x)==1,(where,len(x))
    return x[0]

def mm(v,digits=2):
    if v is None or v=='':return '—'
    return f'{float(v):.{digits}f}'

def count(v):return f'{int(v):,}'
def drawtag(d,x,y,s,c=INK,sz=19):
    put(d,x,y,s,sz,c)
def dot(d,x,y,r,c,inner=None):
    d.ellipse((x-r,y-r,x+r,y+r),fill=c)
    if inner:d.ellipse((x-r+3,y-r+3,x+r-3,y+r-3),fill=inner)
def label(d,x,y,name,value,color=INK):
    put(d,x,y,name,20,MID)
    number(d,x,y+49,value,41,color,True)
def key(d,x,y,name,c):
    line(d,x,y,x+32,y,c,5)
    put(d,x+45,y-3,name,20,MID)
def numbercell(d,x,y,s,c=INK,bold=False,size=22,anchor='rm'):
    number(d,x,y,s,size,c,bold,anchor)
def tickline(d,x,y,x1):
    line(d,x,y,x1,y,STROKE,1)
def title(h,t,tag,trial):
    im=Image.new('RGB',(W,h),BG)
    d=ImageDraw.Draw(im)
    d.rectangle((0,0,W-1,107),INK)
    d.rounded_rectangle((43,26,128,81),10,fill='#baf4df')
    number(d,85,53,'M8',30,INK,True,'mm')
    put(d,158,47,t,34,PAPER,True)
    put(d,W-48,50,'验证集预演' if trial else tag,21,'#cfdfed',False,'rm')
    return im,d

def axes(d,x0,x1,y0,y1,ys,n,log=False):
    fn=math.log if log else float
    y=lambda v:y1-(y1-y0)*(fn(max(ys[0],float(v)))-fn(ys[0]))/(fn(ys[-1])-fn(ys[0]))
    x=lambda j:x0+(x1-x0)*j/max(n-1,1)
    for v in ys:
        tickline(d,x0,y(v),x1)
        numbercell(d,x0-18,y(v),f'{v:g}',MID,False,18)
    ticks=[0]+list(range(4,n,5)) if n>12 else list(range(n))
    for j in ticks:
        numbercell(d,x(j),y1+28,str(j+1),MID,False,17,'mm')
    return x,y

def poly(d,funcs,values,col,width=4,points=False):
    x,y=funcs
    a=[(x(j),y(v)) for j,v in enumerate(values)]
    if len(a)>=2:d.line(a,fill=col,width=width,joint='curve')
    if points or len(a)<10:
        for u,v in a:dot(d,u,v,4,col)

def training(dest,trial):
    seq=rows(A/'learning.csv')
    n=len(seq)
    get=lambda f:np.array([float(r[f]) for r in seq])
    k=int(get('mean_mm').argmin())
    cfg=read(A/'training.json')
    best=seq[k]
    assert trial or (n==50 and best['sha256']==read(A/'freeze.json')['weights'])
    im,d=title(1050,'训练进度与模型选择','验证集选模    /    4 个独立初态    /    批量 32',trial)
    panel(d,40,139,1720,155,14)
    mark=[(74,'已完成轮数',str(n)+' / 50',INK),(377,'参数更新',count(seq[-1]['steps']),INK),
          (715,'最佳验证轮次',str(k+1),SEA),(1025,'验证均值 · mm',mm(best['mean_mm']),BLUE),
          (1370,'显存峰值 · GiB',mm(max(get('peak_GiB')),2),INK)]
    for x,t,v,c in mark:label(d,x,182,t,v,c)
    for x in [346,684,994,1339]:line(d,x,169,x,266)
    for x in (40,913):panel(d,x,320,847,507,14)
    put(d,72,360,'全部材料点误差',25,INK,True)
    put(d,854,360,'mm   ·   对数轴',19,MID,False,'rm')
    put(d,944,360,'各验证初态与等权均值',25,INK,True)
    put(d,1724,360,'mm   ·   线性轴',19,MID,False,'rm')
    key(d,75,412,'训练，含增强',GRAY)
    key(d,302,412,'验证，原图',BLUE)
    key(d,529,412,'近侧边验证',SEA)
    yticks=[2,4,8,16,32,64,128,256]
    scale=axes(d,140,838,465,757,yticks,n,True)
    for f,col in [('train_mm',GRAY),('near_mm',SEA),('mean_mm',BLUE)]:
        poly(d,scale,get(f),col)
    hues=[LILAC,GOLD,SEA,'#8398ad']
    for j,c in enumerate(hues):key(d,948+140*j,412,'VA0'+str(j),c)
    key(d,1516,412,'等权均值',BLUE)
    ymax=max(5,math.ceil(max(get(f'va0{i}_mm').max() for i in range(4))/5)*5)
    step=5 if ymax>=20 else 2
    right=axes(d,990,1713,465,757,list(range(0,ymax+step,step)),n)
    for j,c in enumerate(hues):poly(d,right,get(f'va0{j}_mm'),c,2)
    poly(d,right,get('mean_mm'),BLUE,5)
    for x,y in (scale,right):
        line(d,x(k),465,x(k),757,'#adbecd',1)
        dot(d,x(k),y(best['mean_mm']),9,BLUE,PAPER)
    panel(d,40,855,1720,122,12)
    put(d,76,891,'学习率',22,INK,True)
    put(d,76,935,'三轮预热后，按步余弦衰减',18,MID)
    u=lambda j:405+j*980/max(1,n-1)
    v=lambda z:946-64*float(z)/cfg['lr']
    tickline(d,405,946,1385)
    poly(d,(u,v),get('lr'),BLUE,4)
    put(d,1432,889,'末次更新',17,MID)
    number(d,1432,933,f"{get('lr')[-1]:.4g}",27,INK)
    put(d,45,1010,'横轴为训练轮次。圆点是验证集全被面误差最小的一轮。训练误差来自当轮动态增强及平衡采样，验证误差逐回合、逐初态等权。',19,MID)
    im.save(dest/'training.png')

def geometry(base,dest,trial):
    a=rows(base/'geometry.csv')
    def find(method,part='all',period='all'):
        return match(a,group='all',part=part,method=method,period=period)
    allrgb=find('rgb')
    v=float(allrgb['mean'])
    change=100*(1.-v/float(find('mean')['mean']))
    im,d=title(1118,'单帧图像还原了哪些位置','6 个独立初态    /    18 个回合    /    10,727 帧',trial)
    panel(d,40,138,1720,143,14)
    for x,k,color in [(75,'mean',GRAY),(455,'shuffle',GOLD),(865,'rgb',BLUE)]:
        name=dict(mean='固定训练均值',shuffle='同阶段打乱输入',rgb='当前单帧 RGB')[k]
        label(d,x,176,name+' · mm',mm(find(k)['mean']),color)
    label(d,1300,176,'相对固定模板降低',mm(change,1)+'%',SEA)
    for x in [420,830,1262]:line(d,x,166,x,252)
    panel(d,40,310,833,702)
    put(d,73,352,'不同区域的材料点误差',26,INK,True)
    put(d,837,356,'单位 mm',18,MID,False,'rm')
    regions=[('all','全被面'),('policy64','策略 64 点'),('near','近侧边'),('foot','脚端边'),('head','头端边'),
             ('far','远侧边'),('grasp1','首抓邻域'),('grasp2','重抓邻域'),('visible','顶视可见'),('self_hidden','自遮挡'),('robot_hidden','机器人遮挡')]
    for x,t in [(366,'固定均值'),(518,'打乱均值'),(674,'单图均值'),(835,'单图 P95')]:
        put(d,x,410,t,19,BLUE if x==674 else MID,False,'rm')
    for i,(part,t) in enumerate(regions):
        y=462+47*i
        if part in ('grasp2','all'):d.rounded_rectangle((62,y-21,848,y+22),6,fill=ICE)
        else:tickline(d,70,y-23,834)
        put(d,81,y-2,t,21,INK,part in ('grasp2','all'))
        for x,mode,col in [(366,'mean',GRAY),(518,'shuffle',GOLD),(674,'rgb',BLUE),(835,'rgb',SLATE)]:
            r=find(mode,part)
            numbercell(d,x,y,mm(r['p95' if x==835 else 'mean']),col,x==674,22)
    panel(d,901,310,859,702)
    put(d,937,352,'展开被面上的平均误差',26,INK,True)
    put(d,1724,355,'当前单帧 RGB',19,BLUE,False,'rm')
    vals=np.asarray([float(r['mean_mm']) for r in rows(base/'materials.csv') if r['method']=='rgb'])
    assert vals.shape==(1891,)
    put(d,941,411,'脚端',18,MID)
    put(d,1330,411,'近侧边 · 朝向机器人',19,MID,False,'mm')
    put(d,1720,411,'头端',18,MID,False,'rm')
    # A dedicated, bounded scale for the averaged map. Use the same colour stops
    # as the per-frame films, while explicitly labelling the rescaling here.
    upper=max(10,int(math.ceil(vals.max()/10)*10))
    heat(im,943,441,774,309,vals*100./upper,[int(vals.argmax())],linear=True)
    im.paste(Image.fromarray(np.repeat(heat_colors(np.linspace(0,100,774),linear=True)[None],14,axis=0)),(943,781))
    for j in range(6):
        numbercell(d,943+774*j/5,820,f'{upper*j/5:g}',MID,False,18,'mm')
    tip=int(vals.argmax())
    put(d,942,883,f'白圈为最大值点   #{tip}',21,MID)
    numbercell(d,1714,884,mm(vals.max())+'  mm',RUST,True,27)
    put(d,942,941,f'距脚端 {(60-tip//31)*30} mm，距近侧边 {tip%31*30} mm',20,INK)
    put(d,1714,941,'按未变形材料测距',17,MID,False,'rm')
    put(d,46,1050,'每个顶点始终与同编号真值比较。先算回合统计量，再按初态等权。抓取邻域仅使用已绑定材料点周围 60 mm 的区域。',20,MID)
    put(d,46,1086,'表中各组使用相同帧。图中材料坐标按 30 mm 网格排列，颜色范围以本图色条为准。',18,MID)
    im.save(dest/'geometry.png')
def action(base,dest,trial):
    data=rows(base/'actions.csv')
    def find(stage,group='all',m='rgb'):return match(data,stage=stage,group=group,method=m)
    im,d=title(1082,'只替换 64 个材料点，下一步手会偏多少','B 与 C    /    加权前网络动作    /    1,900 次调用',trial)
    panel(d,41,139,1718,150)
    for x,name,k in [(75,'掀开','uncover'),(634,'盖回','cover'),(1196,'全程','all')]:
        r=find(k)
        label(d,x,178,name+'单步平均偏差',mm(r['mean'])+' mm',BLUE)
        put(d,x+293,180,'P95    /    最大值',18,MID)
        number(d,x+293,230,mm(r['p95'])+'   /   '+mm(r.get('max')),26,INK)
    for x in [601,1166]:line(d,x,165,x,263)
    panel(d,41,315,1718,475)
    put(d,76,358,'分动作比较',25,INK,True)
    key(d,340,360,'均值',BLUE);key(d,482,360,'P95',GOLD)
    put(d,1723,355,'右侧为有符号位移差    /    预测输入减真值输入    /    mm',19,MID,False,'rm')
    show=[('to_knee','向膝拉'),('turn','转向'),('place','放下被角'),('spread','铺展'),('to_foot','拉向脚端'),('drape','垂下被边')]
    for x,t in [(396,'步数'),(965,'均值'),(1091,'P95'),(1215,'最大'),(1415,'ΔX'),(1570,'ΔY'),(1722,'ΔZ')]:
        put(d,x,411,t,19,MID,False,'rm')
    hi=max(.05,max(float(find(s)['p95'] or 0) for s,_ in show)*1.05)
    for i,(s,t) in enumerate(show):
        y=462+i*57
        row=find(s)
        tickline(d,72,y-28,1721)
        if i==3:line(d,72,y-28,1721,y-28,'#adbccc',2)
        put(d,76,y-2,t,21,INK,True)
        number(d,188,y,s,19,MID,False)
        numbercell(d,396,y,count(row['n']))
        if int(row['n']):
            line(d,446,y,856,y,'#e7edf4',3)
            a=446+405*float(row['mean'])/hi
            b=446+405*float(row['p95'])/hi
            line(d,446,y,a,y,BLUE,5)
            dot(d,a,y,7,BLUE)
            line(d,b,y-9,b,y+9,GOLD,4)
        else:put(d,447,y,'无网络调用',19,MUTE)
        for x,f,col in [(965,'mean',BLUE),(1091,'p95',INK),(1215,'max',INK),(1415,'delta_x',SLATE),(1570,'delta_y',SLATE),(1722,'delta_z',SLATE)]:
            val=row.get(f)
            z=f'{float(val):+.3f}' if val and f.startswith('delta') else mm(val)
            numbercell(d,x,y,z,col,x==965,23)
    for x,k,name in [(41,'B','B   /   动作网络'),(915,'C','C   /   网络 + MPPI')]:
        panel(d,x,817,844,131)
        put(d,x+34,863,name,22,INK,True)
        put(d,x+34,909,'平均偏差    /    mm',18,MID)
        for j,(stage,t) in enumerate([('uncover','掀开'),('cover','盖回'),('all','全程')]):
            xx=x+323+178*j
            put(d,xx,854,t,18,MID)
            number(d,xx,903,mm(find(stage,k)['mean']),30,BLUE)
    put(d,47,984,'+X 朝脚端，+Y 远离机器人，+Z 向上。均值取每步位移差的长度再分层平均，各轴差保留符号，正负会抵消。',19,MID)
    put(d,47,1027,'M7 的姿态、夹爪开度、阶段、锚点和归一化保持不变。C 使用 MPPI 加权前的网络输出。这些数值不能用于推断视觉闭环成功率。',19,MID)
    im.save(dest/'actions.png')

def operations(base,dest,trial):
    raw=rows(base/'threshold_cases.csv')
    sel=[r for r in rows(base/'scan_episodes.csv') if r['method']=='rgb']
    if trial:sel=sel[:18]
    assert len(sel)==18
    labels=[('right_calf','S1','掀开后覆盖','≤ 20%'),('right_calf','S2','盖回后覆盖','≥ 90%'),
            ('max_exposure','S1','掀开后最大误露','≤ 10%'),('max_exposure','S2','盖回后最大误露','≤ 10%')]
    im,d=title(1315,'覆盖判断与重抓候选','全部对照回合    /    右小腿为目标    /    固定假人几何',trial)
    panel(d,41,139,1718,1050)
    put(d,76,181,'覆盖与误露按「真值 → 预测」排列，单位 %',23,INK,True)
    for pos,t,c in [(849,'一致',TINT),(1008,'误判通过','#ffdbca'),(1206,'误判失败','#ffeed2'),(1405,'未到达或无定义','#e6ebf0')]:
        d.rounded_rectangle((pos,169,pos+27,196),4,fill=c)
        put(d,pos+38,180,t,18,MID)
    put(d,79,262,'回合',20,MID)
    for j,(reg,k,t,op) in enumerate(labels):
        x=368+233*j
        put(d,x,253,t,20,INK,True,'mm')
        put(d,x,288,k+'   /   '+op,18,MID,False,'mm')
    for x,t in [(1411,'候选'),(1622,'定位误差')]:
        put(d,x,253,t,20,INK,True,'mm')
        put(d,x,288,'真值 → 预测' if x==1411 else 'mm',18,MID,False,'mm')
    for j,r in enumerate(sel):
        y=342+46*j
        code=r['scene'].upper()+'   /   '+r['group']
        if j%3==0:line(d,67,y-23,1731,y-23,'#b6c6d5',1)
        number(d,82,y,code,20,SLATE,True)
        for h,(region,state,_,_) in enumerate(labels):
            a=match(raw,idx=r['idx'],method='rgb',state=state,region=region)
            x=368+233*h
            c='#eef2f6' if not int(a['n']) else '#ffdbca' if int(a['false_pass']) else '#ffeed2' if int(a['false_fail']) else TINT
            d.rounded_rectangle((x-113,y-18,x+113,y+18),4,fill=c)
            if int(a['n']):
                numbercell(d,x-23,y,mm(a['truth_pct']),SLATE,False,19)
                put(d,x,y-1,'→',17,MID,False,'mm')
                numbercell(d,x+23,y,mm(a['estimate_pct']),RUST if int(a['flip']) else INK,True,19,'lm')
            else:numbercell(d,x,y,'—',MUTE,False,19,'mm')
        if int(r['n']):
            ok=int(r['ref_found'])==int(r['pred_found'])
            s=('有' if int(r['ref_found']) else '无')+'  →  '+('有' if int(r['pred_found']) else '无')
            put(d,1411,y-2,s,19,SEA if ok else RUST,True,'mm')
        else:numbercell(d,1411,y,'—',MUTE,False,19,'mm')
        numbercell(d,1622,y,mm(r.get('location_mm')),INK,False,21,'mm')
    put(d,46,1223,'覆盖是右小腿投影比例。误露以各方法自己的初始掩码为基准，取其他四个区域的最大值。横线表示相应状态缺失或指标无法定义。',19,MID)
    put(d,46,1266,'定位误差取预测所选材料边中点与真值中同一条边中点的距离。没有预测候选时留空，候选可达不等于夹持成功。',19,MID)
    im.save(dest/'operations.png')

def run(dest,trial=None):
    dest.mkdir(exist_ok=True,parents=True)
    source=trial or R/'comparison'
    training(dest,bool(trial))
    geometry(source,dest,bool(trial))
    action(source,dest,bool(trial))
    operations(source,dest,bool(trial))
    print('CHARTS_OK',dest,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--trial',type=Path)
    p.add_argument('--out',type=Path,default=A/'figures')
    a=p.parse_args()
    run(a.out,a.trial)
