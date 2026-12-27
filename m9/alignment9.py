"""Pair the two actual closure samples and compare against the visual estimate.
No simulator, controller, weights, or camera is used here.
"""
from pathlib import Path
from functools import lru_cache
import argparse,csv,io,math
from summary9 import readrows,HERE

def samples(r,prefix):
    if not r or r.get(prefix+'_spans')!='1':return None
    a,b=(float(r[f'{prefix}_depth_{side}_mm']) for side in ('minus','plus'))
    y,z=(float(r[f'{prefix}_y_{side}_mm']) for side in ('minus','plus'))
    depth=min(a,b)
    normal=max(abs(y),abs(z))
    gap=min(depth,12-max(a,b),2-normal)
    assert all(math.isfinite(k) for k in (a,b,y,z))
    assert abs(gap-float(r[prefix+'_margin_mm']))<1.e-7
    assert (gap>=0)==(r[prefix+'_inside']=='1')
    return dict(shallow_mm=depth,deep_mm=max(a,b),off_mm=normal,
            too_shallow=int(depth<0),too_deep=int(max(a,b)>12),off_axis=int(normal>2),margin_mm=gap)

def paired(folder,partial):
    rows=readrows(folder/'grips.csv')
    cols='shallow_mm deep_mm off_mm too_shallow too_deep off_axis margin_mm'.split()
    d={}
    for r in rows:
        if int(r['grasp'])!=1:continue
        k=r['test'],r['key'],r['group']
        assert k not in d
        d[k]=r
    a=[]
    for t,k in sorted({(t,k) for t,k,g in d},key=lambda x:(x[0]!='normal',x[1])):
        if any((t,k,g) not in d for g in 'ABCD'):
            assert partial
            continue
        for g,h in ('AB','CD'):
            x,y=d[t,k,g],d[t,k,h]
            # Both policies see the identical sensor and execute the same
            # commands up to and including closure. Count the state only once.
            assert all(v==y[m] for m,v in x.items() if m!='group'),(k,g,h)
        old,new=d[t,k,'A'],d[t,k,'C']
        rec=dict(test=t,key=k,truth_edge=old['edge'],visual_edge=new['edge'],truth_bound=old['actual'],
             visual_claim=new['estimated'],visual_bound=new['actual'],
             visual_blocked=new['blocked_on_truth'],visual_entry_hit=new['during_entry_hit'])
        for label,r,s in [('truth',old,'true'),('estimate',new,'est'),('observed',new,'true')]:
            q=samples(r,s)
            rec.update({label+'_'+m:q[m] if q is not None else '' for m in cols})
        a.append(rec)
    if not partial:assert len(a)==40
    return a

def csvdata(a):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(a[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(a)
    return buf.getvalue().encode('utf-8')

def figure(rows,path):
    from PIL import Image,ImageDraw,ImageFont
    f=Path('/usr/share/fonts/opentype/noto')
    is_win=not (f/'NotoSansCJK-Regular.ttc').is_file()
    @lru_cache(None)
    def font(size,bold):
        file=(Path('C:/Windows/Fonts')/('msyhbd.ttc' if bold else 'msyh.ttc') if is_win else
            f/('NotoSansCJK-Bold.ttc' if bold else 'NotoSansCJK-Regular.ttc'))
        return ImageFont.truetype(str(file),size*2,index=0 if is_win else 2)
    rows=[r for r in rows if r['test']=='normal']
    if not rows:return
    dark='#102b38';navy='#23598b';jade='#087f75';red='#b84520'
    ash='#496473';grid='#cfdcde';pale='#e6f4ed';paper='#ffffff'
    n=len(rows)
    W=1680;step=45;top=297;bottom=top+step*n;H=bottom+184
    im=Image.new('RGB',(W*2,H*2),paper)
    dr=ImageDraw.Draw(im)
    def xy(*a):return tuple(round(i*2) for i in a)
    def label(x,y,text,size=21,col=dark,b=False,anchor='lm'):
        dr.text(xy(x,y),text,fill=col,font=font(size,b),anchor=anchor)
    def line(x,y,h,j,c,w=1):dr.line(xy(x,y,h,j),c,w*2)
    def box(x,y,h,j,c):dr.rectangle(xy(x,y,h,j),fill=c)
    def dot(i,x,y):
        if i==0:
            dr.ellipse(xy(x-6,y-6,x+6,y+6),fill=navy,outline=paper,width=2)
        elif i==1:
            dr.ellipse(xy(x-7,y-7,x+7,y+7),fill=paper,outline=jade,width=5)
        else:
            dr.polygon(xy(x-8,y,x,y-8,x+8,y,x,y+8),fill=red,outline=paper,width=2)
    box(0,0,W,112,dark)
    label(40,37,'首抓闭合时，被边进了夹口吗？',34,paper,True)
    label(42,84,'正常组   /   每行一个初态   /   同感知两组在首抓时的记录逐项一致',21,'#bad6d8')
    false=sum(r['visual_bound']=='0' and r['visual_claim']=='1' for r in rows)
    closed=sum(r['visual_bound']!='' for r in rows)
    right=sum(r['visual_bound']=='1' for r in rows)
    label(W-40,39,f'视觉组实际抓住  {right} / {closed}',27,'#8be4c8',True,'rm')
    label(W-40,82,f'夹空却判为抓住  {false} 次',21,paper,False,'rm')
    for i,x,s in [(0,57,'甲乙实际位置'),(1,296,'丙丁估计位置'),(2,545,'丙丁实际位置')]:
        dot(i,x,153)
        label(x+20,153,s,21,dark,True)
    line(811,153,858,153,'#89969b',3)
    label(877,153,'视觉估计与实际的差距')
    box(1234,141,1280,166,pale)
    label(1296,153,'本列满足几何条件的区域')
    line(40,186,W-40,186,grid)
    label(48,228,'初态',23,dark,True)
    label(1532,228,'丙丁首抓',23,dark,True,'mm')
    specs=[('shallow_mm',160,759,'两点中较浅的夹入深度  /  mm',-6,3),
           ('off_mm',851,1382,'两点中较大的法向偏移绝对值  /  mm',0,7)]
    def judge(x):
        return {('1','1'):('抓住判有',jade),('1','0'):('抓住判空',red),('0','1'):('夹空判有',red),
                ('0','0'):('夹空判空',dark)}.get((x['visual_bound'],x['visual_claim']),('未闭合',ash))
    for prop,L,R,name,lo,hi in specs:
        vals=[float(r[k+'_'+prop]) for r in rows for k in ('estimate','observed','truth') if r[k+'_'+prop]!='']
        xmin=math.floor(min(vals+[lo])-.22) if lo else 0
        xmax=math.ceil(max(vals+[hi])+.22)
        X=lambda v:L+(R-L)*(v-xmin)/(xmax-xmin)
        label((L+R)/2,223,name,23,dark,True,'mm')
        depth=prop=='shallow_mm'
        box(X(0),top,X(min(xmax,12) if depth else 2),bottom,pale)
        for v in range(xmin,xmax+1):
            cross=(v in (0,12)) if depth else v==2
            line(X(v),top,X(v),bottom,'#699280' if cross else grid,2 if cross else 1)
            label(X(v),267,str(v),19,ash,False,'mm')
        for i,r in enumerate(rows):
            y=top+step*i+step/2
            values=[r[k+'_'+prop] for k in ('truth','estimate','observed')]
            if values[1]!='' and values[2]!='':
                line(X(values[1]),y-3,X(values[2]),y-3,'#99a6aa',2)
            for j,v in enumerate(values):
                if v!='':dot(j,X(v),y+(10 if j==0 else -3))
    for i,r in enumerate(rows):
        y=top+step*i
        if i:line(40,y,W-40,y,'#dce5e6')
        label(52,y+step/2,r['key'][-2:],21,ash,True)
        word,col=judge(r)
        label(1532,y+step/2,word,21,col,False,'mm')
    for y in (top,bottom):line(40,y,W-40,y,'#9db2b5',2)
    z=[r for r in rows if r['observed_margin_mm']!='']
    if z:
        lack=sum(r['observed_too_shallow'] for r in z)
        norm=sum(r['observed_off_axis'] for r in z)
        both=sum(r['observed_too_shallow']*r['observed_off_axis'] for r in z)
        label(42,bottom+39,f'丙丁实际样点可测 {len(z)} 对，夹入不足 {lack} 对，法向超限 {norm} 对，其中两项同时出现 {both} 对。',23,dark,True)
    label(42,bottom+90,'在所选材料边上，沿夹指横向 ±8 mm 取样。两点都要夹入 0 至 12 mm，法向偏移均须在 ±2 mm 内。负深度表示还在夹口外。',20,ash)
    label(42,bottom+133,'图中只画最浅深度和最大法向偏移。实际绑定还取决于最深点、遮挡及单点退路。超出所选边跨度或未闭合的点留空。',20,ash)
    im.resize((W,H),Image.Resampling.LANCZOS).save(path)

def run(folder,partial,build=False):
    pairs=paired(folder,partial)
    if not pairs:return
    path=folder/'alignment.csv'
    data=csvdata(pairs)
    if build:
        path.write_bytes(data)
        figure(pairs,folder/'alignment.png')
    assert data==path.read_bytes()
    return pairs

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path,nargs='?',default=HERE/'evidence')
    ap.add_argument('--partial',action='store_true')
    ap.add_argument('--build',action='store_true')
    args=ap.parse_args()
    print('Unique first-grasp comparisons',len(run(args.folder,args.partial,args.build) or []))
