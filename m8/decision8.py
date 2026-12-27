"""Show every RGB right-calf threshold change by its exact M7 scoring samples."""
import numpy as np
from PIL import Image,ImageDraw
from charts8 import title, panel, put, number, MID, SEA, BLUE, INK, RUST, SLATE
from film8 import Sample, camdir, load, rows, read, project, A, R, TOP, M

def sheet():
    base=R/'comparison'
    z=load(base/'checkpoints.npz')
    pts=load(M/'evidence/regions.npz')['right_calf_xyz']
    n=len(pts)
    cal=read(A/'calibration.json')
    uv,_=project(pts,cal['K'],np.linalg.inv(cal['T_bed_optical']))
    off=np.rint((pts[:,:2]-pts[:,:2].min(0))/.002).astype(int)
    np.testing.assert_allclose(off*.002,pts[:,:2]-pts[:,:2].min(0),rtol=0,atol=1.e-8)
    w,h=off.max(0)+1
    assert (w,h)==(174,66) and len(np.unique(off,axis=0))==n
    xx,yy=w-1-off[:,0],off[:,1]
    vals=[r for r in rows(base/'threshold_cases.csv') if r['region']=='right_calf'
          and r['state'] in ('S1','S2') and r['method']=='rgb' and r['flip']=='1']
    vals.sort(key=lambda a:(a['state'],int(a['idx'])))
    why=rows(A/'figures/heights.csv')
    length=286+467*len(vals)+113
    image,d=title(length,'右小腿覆盖率在哪些回合判反了','2 mm 投影网格   /   每次判定使用相同的假人区域',False)
    for x,c,t in [(62,'#c4cfdc','未覆盖'),(254,SEA,'真值覆盖'),(475,BLUE,'预测覆盖'),(687,'#db612d','漏算覆盖'),(904,'#a54eb9','多算覆盖')]:
        d.rounded_rectangle((x,148,x+28,176),4,fill=c)
        put(d,x+39,160,t,20,SLATE)
    put(d,1740,160,f'分母为整块右小腿的 {n:,} 个采样点',21,MID,False,'rm')
    put(d,62,222,'从床上方向下看，图左为脚端，图上靠近机器人。后两列均为床面投影，灰色表示该方法判为未覆盖。',21,MID)
    t0=np.rint(uv.mean(0)-[174,66]).astype('i')
    for j,r in enumerate(vals):
        y=274+467*j
        idx,t=int(r['idx']),int(r['tick'])
        k,=np.flatnonzero((z['episode']==idx)&(z['tick']==t))
        gt,model=[np.unpackbits(z[m+'_right_calf'][k])[:n].astype(bool) for m in ['truth','rgb']]
        a,b=gt.mean()*100,model.mean()*100
        np.testing.assert_allclose([a,b],[float(r['truth_pct']),float(r['estimate_pct'])],atol=1.e-8)
        S1=r['state']=='S1'
        note='掀开落稳 · S1　目标 ≤20%' if S1 else '盖回落稳 · S2　目标 ≥90%'
        status='真值未通过，预测通过' if int(r['false_pass']) else '真值通过，预测未通过'
        panel(d,40,y,1718,448)
        number(d,74,y+38,r['scene'].upper()+'  /  '+r['group']+'       TICK '+str(t),23,INK,True)
        put(d,625,y+36,note,23,INK,True)
        put(d,1727,y+36,status,22,RUST,True,'rm')
        case=Sample(camdir(r['episode']))
        i=(t-1440)//5
        assert case.index[TOP+'_tick'][i]==t
        rgb=case.picture(TOP,i)
        x0,y0=t0
        patch=rgb[y0:y0+132,x0:x0+348]
        image.paste(Image.fromarray(patch).resize((522,198),Image.Resampling.LANCZOS),(74,y+132))
        put(d,75,y+93,'顶视 RGB 局部',20,MID)
        for x,data,col,name in [(637,gt,SEA,'真值'),(1200,model,BLUE,'预测')]:
            canvas=np.full((h,w,3),249,'u1')
            canvas[yy,xx]=[196,207,220]
            canvas[yy[data],xx[data]]=bytestrip(col)
            if name=='预测':
                for mask,c in [(gt&~model,'#db612d'),(model&~gt,'#a54eb9')]:
                    canvas[yy[mask],xx[mask]]=bytestrip(c)
            image.paste(Image.fromarray(canvas).resize((522,198),Image.Resampling.NEAREST),(x,y+132))
            put(d,x,y+93,f'{name}覆盖   {100*data.mean():.2f}%    /    {data.sum():,} 点',21,col,True)
        put(d,75,y+362,f'预测相对真值    {b-a:+.2f} 个百分点',20,SLATE)
        put(d,637,y+362,f'漏算覆盖    {(gt&~model).sum():,} 点',20,RUST)
        put(d,1200,y+362,f'多算覆盖    {(model&~gt).sum():,} 点',20,'#8f3899')
        diag,=[a for a in why if a['episode']==r['episode'] and a['state']==r['state']]
        assert int(diag['miss'])==(gt&~model).sum()
        missing=f"漏算点中，{int(diag['miss_no_xy']):,} 点未落在预测被面的平面范围内，{int(diag['miss_below']):,} 点的预测被面低于小腿采样面"
        if diag['shortfall_p50_mm']:missing+=f"，低于采样面的距离中位数为 {float(diag['shortfall_p50_mm']):.2f} mm"
        put(d,75,y+411,missing+'。',19,SLATE)
    put(d,54,length-62,'橙色是真值覆盖但预测漏掉的点，紫色是预测多算的点。只标记此指标的判反，不改变原回合记录。',20,MID)
    out=A/'figures'
    out.mkdir(exist_ok=True,parents=True)
    image.save(out/'decisions.png')
    print('DECISIONS_OK',len(vals),n)

def bytestrip(c):
    return list(bytes.fromhex(c[1:]))

if __name__=='__main__':sheet()
