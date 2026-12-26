"""Side-by-side measured states, support diagnostics and an early rejected grasp."""
from pathlib import Path
import json
import sys
import numpy as np
from PIL import Image,ImageDraw
from render import Room,View
from shots import TOP,paint_mask,COVER,OPENED
from replay import text,INK,MUTED,WHITE
from assess import target,save

HERE = Path(__file__).resolve().parent
TEAL = '#056e68'
RED = '#b1402c'
BG = '#f6f9fa'


def load(p):
    return json.loads(p.read_text())


def canvas(size,title,tag,accent=TEAL):
    im = Image.new('RGB',size,BG)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((40,32,48,92),4,accent)
    text(d,69,60,title,42,INK,True)
    text(d,size[0]-40,62,tag,24,accent,True,'rm')
    return im,d


def legend(d,x,y):
    for col,s in ((COVER,'已覆盖'),(OPENED,'已露出')):
        d.ellipse((x,y-9,x+18,y+9),fill=col)
        text(d,x+31,y,s,23,INK,True)
        x += 149


def states(folder,dst):
    scene = Room(folder)
    label = {'S0':'初始铺被','S1':'掀开落稳','S2':'盖回落稳'}
    data = np.load(folder/'masks.npz')
    scores = load(folder/'scores.json')
    q,ticks,names = data['q'],data['tick'],data['names']
    xy = data['right_calf_xyz'][:,:2]
    masks = data['right_calf_covered']
    top = View(scene,(1800,820),'top',override=TOP)
    for i,key in enumerate(names):
        state = scores[key]
        a = top.render(q[i])
        paint_mask(a,top,xy,masks[i])
        im,d = canvas((1880,1090),key+'   /   '+label[key],
                      f"物理步  {ticks[i]}    ·    2 mm 竖直投影    ·    隐去 H1")
        im.paste(a,(40,120))
        legend(d,75,163)
        text(d,1806,163,'右小腿    '+format(masks[i].mean(),'.2%'),30,TEAL,True,'rm')
        text(d,40,990,f"覆盖点    {masks[i].sum():,}  /  {len(xy):,}",30,INK,True)
        text(d,1840,990,'头面遮盖    '+str(state['face']['covered'])+' 点',26,INK,True,'rm')
        x = 40
        for name,k in [('对侧小腿','other_calf'),('右大腿','right_thigh'),('左大腿','left_thigh'),('躯干','trunk')]:
            v = state[k]
            fraction = '无分母' if v['exposed'] is None else format(v['exposed'],'.2%')
            text(d,x,1045,f"{name}误露    {v['lost']:,} / {v['baseline_covered']:,}    {fraction}",21,MUTED)
            x += 469
        im.save(dst/(key+'.png'))
    del top
    view = View(scene,(600,420),'top',override=dict(eye=[.18,-.46,1.62],center=[.381,-.04,.892],span=1.105))
    bird = View(scene,(600,304),'top',override=TOP)
    im,d = canvas((1920,1100),'H1  /  右小腿覆盖变化','M5    ·    同一回合    /    120 Hz')
    legend(d,42,145)
    text(d,1880,145,'上排为右小腿近景，下排为竖直投影。三个状态均已松爪并落稳。',23,MUTED,False,'rm')
    for i,key in enumerate(names):
        x = 40+i*620
        text(d,x,216,key+'   '+label[key],31,INK,True)
        text(d,x+600,214,format(masks[i].mean(),'.2%'),39,TEAL,True,'rm')
        im.paste(view.render(q[i]),(x,256))
        a = bird.render(q[i])
        paint_mask(a,bird,xy,masks[i])
        im.paste(a,(x,687))
        text(d,x,1039,f"物理步  {ticks[i]}",23,MUTED)
        text(d,x+600,1039,f"覆盖  {masks[i].sum():,} / {len(xy):,} 点",23,INK,True,'rm')
    im.save(dst/'compare.png')
    del scene,view,bird


def timeout(folder,dst):
    scene = Room(folder)
    x = np.load(folder/'settling0.npz')['q']
    state = load(folder/'states.json')['S0']
    spans = np.linalg.norm(np.ptp(x,axis=0),axis=1)*1000
    i = int(spans.argmax())
    view = View(scene,(1160,644),'top',override=TOP)
    im,d = canvas((1840,968),'初态检查  /  被子沿 Y 偏移 +20 mm','M5    ·    未通过落稳检查',RED)
    im.paste(view.render(x[-1]),(40,124))
    px,py = view.xy(x[-1,i])+[40,124]
    d.ellipse((px-14,py-14,px+14,py+14),outline=RED,width=5)
    d.line((px-9,py-10,px-58,py-56,px-178,py-56),fill=RED,width=3)
    text(d,px-184,py-57,f"材料点 {i}",23,RED,True,'rm')
    text(d,1250,160,'最后 60 步  /  0.50 s',29,INK,True)
    for j,(name,k,unit,threshold) in enumerate([
       ('速度均方根','rms_mm_s','mm/s',10.),('位移范围均方根','rms_extent_mm','mm',1.5),
       ('最大位移范围','max_extent_mm','mm',7.5)]):
        y = 237+j*70
        value = state['window'][k]
        text(d,1250,y,name,23,INK)
        text(d,1792,y,f"{value:.3f} / {threshold:g}  {unit}",23,RED if value>threshold else TEAL,True,'rm')
    d.line((1250,425,1792,425),fill='#c9d6dc',width=2)
    text(d,1250,471,f"{i} 号点相对第 1380 步的位移",23,INK,True)
    v = (x[:,i]-x[0,i])*1000
    peak = max(2,int(np.ceil(abs(v).max())))
    for j in (-peak,0,peak):
        y = 606-j*88/peak
        text(d,1300,y,str(j),18,MUTED,False,'rm')
        d.line((1314,y,1788,y),fill='#c7d6dc',width=1)
    for j,color in enumerate((MUTED,TEAL,RED)):
        pts = [(1314+474*k/(len(v)-1),606-88*row[j]/peak) for k,row in enumerate(v)]
        d.line(pts,fill=color,width=4)
        text(d,1330+j*172,740,'XYZ'[j]+'  (mm)',21,color,True)
    if not state['stable']:
        text(d,40,833,'第 1440 步仍未落稳，保留末帧并停止，未启动抓取。',29,RED,True)
    text(d,40,901,'最大位移范围按每个点的 X、Y、Z 坐标极差合成，再对所有材料点取最大值。',24,MUTED)
    im.save(dst/'timeout.png')
    np.savez_compressed(dst.parent/'timeout_trace.npz',tick=np.arange(1380,1441),material=i,xyz=x[:,i])


def early(folder,dst):
    scene = Room(folder)
    d0 = np.load(HERE/'examples/initial.npz')
    r = target(scene.cfg,scene.body)
    view = View(scene,(596,400),'top',override=dict(eye=[0,0,1],center=[.284,0,.88],span=1.44))
    im,d = canvas((1920,744),'早期失败样例   /   松手后被子滑回','开发记录    ·    未计入固定规则的三回合',RED)
    for j,(i,label) in enumerate([(0,'S0 初始'),(2,'提拉中'),(6,'S1 落稳')]):
        x = 46+j*616
        q = d0['u01_q'][i]
        mask = r.check(q,scene.faces)
        a = view.render(q)
        paint_mask(a,view,r.xy,mask)
        im.paste(a,(x,191))
        text(d,x,148,label,28,INK,True)
        text(d,x+596,148,f"{mask.mean():.2%}",31,TEAL,True,'rm')
        text(d,x,626,'物理步  '+str(d0['u01_tick'][i]),22,MUTED)
    text(d,46,692,'1271 号点单点夹持，松开时工作点 Y 为 0.08 m。撤手后右小腿又被完全盖住。',25,INK,True)
    im.save(dst/'early.png')


if __name__=='__main__':
    root = Path(sys.argv[1])
    dest = root/'figures'
    dest.mkdir(exist_ok=True)
    states(root/'main',dest)
    early(root/'main',dest)
    if not load(root/'plus20/states.json')['S0']['stable']:
        timeout(root/'plus20',dest)
