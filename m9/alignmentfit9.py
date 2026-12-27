"""Recompute frame geometry and the separate-strip choice locally. NumPy only."""
from pathlib import Path
from statistics import median
import io,json,csv,hashlib
import numpy as np
from localfit9 import stripfit,S
from checkbranch9 import sha,load,equal,unit,angle,frame,csvtext,md

def scores(x,g):
    p,t,n=frame(g)
    def metric(p0,t0,u0):
        return dict(mid_mm=float(np.linalg.norm(p0-p)*1000),tangent_deg=float(angle(unit(t0),t)),
                    normal_deg=float(angle(unit(np.cross(t0,u0)),n)))
    original=metric((x[2,0]+x[3,0])/2,x[3,0]-x[2,0],x[2,1]-x[2,0])
    shared=metric(x[:,0].mean(0),S@x.mean(1)/(S@S),(x[:,1]-x[:,0]).mean(0))
    chosen=metric(*stripfit(x))
    return dict(old=original,shared=shared,fit=chosen)

def selection(folder):
    select=load(folder/'selection.json')
    original=load(folder/'six.json')
    all_=load(folder/'alignment_dev.json')
    assert sha(folder/'six.json')==select['original_measurements']
    assert select['algorithm']==all_['implementation']==sha(Path(__file__).with_name('localfit9.py'))
    assert original['formal']==all_['formal']
    held=select['held_back_dev']
    assert held=='ab04' and held not in select['observed']
    assert original['observations']==[r for r in all_['observations'] if r['key']!=held]
    ref=list(csv.DictReader(io.StringIO((folder/'alignment_dev.csv').read_bytes().decode())))
    results=[]
    assert len(original['observations'])==30 and len(all_['observations'])==35==len(ref)
    for r,x in zip(all_['observations'],ref):
        assert r['key']==x['key'] and int(x['tick'])==r['tick']
        d=scores(np.asarray(r['patch']),np.asarray(r['gt']))
        out=dict(key=r['key'],tick=r['tick'],last=int(x['final']),selection=int(r['key']!=held))
        for kind,z in d.items():
            for name,num in z.items():
                k=kind+'_'+name
                if kind!='shared':equal(num,float(x[k]))
                out[k]=num
        results.append(out)
    table=[['观察集合','帧','局部定位','中点误差 mm','切向误差 °','法向误差 °']]
    for label,test in [('选择前的 6 个开发初态',lambda r:r['selection']),('另一个开发初态 ab04',lambda r:not r['selection']),
         ('7 个开发初态全部',lambda r:True),('7 个开发初态末次跟踪',lambda r:r['last'])]:
        group=[r for r in results if test(r)]
        for code,title in [('old','原版'),('shared','共用切向'),('fit','双线拟合')]:
            metrics=[f"{median(r[code+'_'+k] for r in group):.3f}" for k in ('mid_mm','tangent_deg','normal_deg')]
            table.append([label,len(group),title,*metrics])
    lines=['# M9.2　为什么只改首抓局部几何',
       'M9.1 的同状态替换能让一部分夹空转为实际绑定。为判断单帧局部几何能否改善，在旧丙组的选边与靠近观测上保持材料编号、帧与关节不变，比较中点、切向和表面法向。下表为中位数。每个初态取一次扫描和四次跟踪，同一轨迹中的帧有相关性。',
       md(table),
       '被边与内侧条带会相对扭转。若两条带共用一个切向，虽然中点有改善，法向误差反而变大。由此选择分别拟合两条线。六个开发初态用于这个判断。锁定时第七个开发初态 ab04 尚未完成，随后只作补查。两类数据都属于开发集。表中的共用切向只在已存帧上计算，没有另起一组闭环。',
       '取被边材料段两端，沿边向两侧各多取两个点，再取每个点向内相邻的一点。两条带各 6 点，横坐标依次为 −2.5、−1.5、−0.5、0.5、1.5、2.5。对每条带在三维床坐标中独立做最小二乘直线拟合。外侧直线在 0 处的位置是中点，方向是切向。法向沿用原叉积定义，向内向量取两条拟合线在 −0.5 处的差。邻域不足或退化时保留原几何。',
       'M5 原选边代码只在生成这一段的候选姿态时读取拟合的三个点。进入检查、闭合判断与网络输入仍使用原单帧估计，真实夹持仍由执行物理决定。重抓、松手、阈值和网络都没改。拟合不使用预留初态、上个时刻、图像之外的传感通道或执行世界真值。',
       '误差下降不直接等于夹持改善。尤其最后一次跟踪仍可能有整体位置偏差。闭环表另报夹入深度、真实绑定和整轮验收。',
       '[逐帧配对](comparison.csv) · [锁定选择](selection.json) · [原始六组局部观测](six.json) · [全部开发局部观测](alignment_dev.json)']
    return {'comparison.csv':csvtext(results),'ALIGNMENT.md':'\n\n'.join(lines)+'\n'}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,default=Path(__file__).parent/'revision/validation')
    p.add_argument('--build',action='store_true')
    x=p.parse_args()
    for name,data in selection(x.input).items():
        h=x.input/name
        if x.build:h.write_bytes(data.encode())
        if name.endswith('.csv') and not x.build:
            # Last bits of numpy trigonometry vary with the platform.
            a=list(csv.DictReader(io.StringIO(h.read_bytes().decode())))
            b=list(csv.DictReader(io.StringIO(data)))
            assert len(a)==len(b)
            for r,s in zip(a,b):
                for k,v in s.items():
                    if k=='key':assert r[k]==v
                    else:equal(float(r[k]),float(v))
        else:assert h.read_bytes()==data.encode(),h
    print('35 matched geometry samples verified.')
