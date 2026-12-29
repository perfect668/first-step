"""24 Hz synchronized counterfactual review, rendered from saved simulation states.
Only the review sees truth. No retiming, interpolated controls, action editing or reset.
"""
import argparse,sys,time,subprocess,os,json
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw
from common9 import Z,read,dump,sha,load,table
from film7 import room_for,Views,project,SCENE,encoder,probe
from quad7 import ACTION
from replay import font
from evaluate93 import GROUPS,score,FINGERS
from queue9 import lock

BG='#091825'
PANEL='#162c3d'
LIGHT='#f6f9fb'
MUTED='#b4c7d4'
RED='#ff937e'
MINT='#81e3bd'
AMBER='#ffcc79'
COLORS=['#bdd2e7','#86bcff','#72dccc','#efbd7e']
TITLES=['顶视 RGB','顶视 RGB-D','双视角 RGB-D','双视角 RGB-D · 试提']
PHASE=dict(ACTION,S0='初态落稳')
CAMERA=dict(SCENE,center=[-.06,-.27,.72],span=3.12)
MAIN=(590,328)
ZOOM=(324,162)
@lru_cache(1024)
def face(size,strong):return font(size,strong)
def txt(d,x,y,s,px=20,color=LIGHT,b=False,anchor='lm',width=None):
    while width and px>14 and d.textlength(s,font=face(px,b))>width:px-=1
    d.text((x,y),s,font=face(px,b),fill=color,anchor=anchor)
def chip(d,x,y,s,bg=PANEL,color=LIGHT):
    w=d.textlength(s,font=face(16,True))
    d.rounded_rectangle((x,y,x+w+16,y+25),4,bg)
    txt(d,x+8,y+12,s,16,color,True)
def tag(ids):
    return '空' if not ids else '/'.join(map(str,ids))
def stop_label(row):
    r=row
    if r['passed']:return '整轮通过'
    if r['first'] is None:return '首抓未到达'
    if r['g1_new']=='reject':return '首抓拒判'
    if r['g1_new']=='empty':return '首抓判空'
    if r['rescan']==0:return '无可行折边'
    if r['g2_new']=='reject':return '重抓拒判'
    if r['g2_new']=='empty':return '重抓判空'
    if 'speed' in r['stopped']:return '速度限位'
    if 'unreachable' in r['stopped']:return '逆解未通过'
    if r['stopped']:return '控制中止'
    if r['hit_pairs']:return '相交未通过'
    if r['penetration']:return '检测到穿透'
    return '整轮未通过'

class Branch:
    def __init__(self,p):
        self.p=p
        self.g=p.name
        self.index=GROUPS.index(self.g)
        self.row,self.contacts=score(p)
        self.color=COLORS[self.index]
        self.end=self.row['last_tick']
        self.states=read(p/'states.json')
        self.rel=[e['tick'] for e in read(p/'events.json') if e['event']=='release']
        self.v=v=load(p/'frames.npz')
        self.times=set(x['tick'] for x in read(p/'timing.json'))
        room=room_for(p)
        self.cam=Views(room,v,MAIN,ZOOM,CAMERA)
        self.xy,self.count,self.mask=project(room,v)
        assert len(self.xy)==9400
        np.testing.assert_array_equal(self.count,load(p/'coverage.npz')['count'][::5])
        z=load(p/'intersections.npz')
        use=[i for i,pair in enumerate(z['pairs']) if 'shell' in pair and any(k in FINGERS for k in pair)]
        self.fingers=set((1440+((z['tick'][(z['first_face'][:,use]>=0).any(1)]-1440+4)//5)*5).tolist())
        self.prev=-1
    def pictures(self,i):
        if self.prev!=i:
            self.pics=self.cam.render(i,self.v['q'][i],self.xy,self.mask[i])
            self.prev=i
        return self.pics

    def paint(self,canvas,x,y,common):
        v,r=self.v,self.row
        tick=min(common,self.end)
        i=(tick-1440)//5
        assert v['tick'][i]==tick
        phase=str(v['phase'][i])
        scene,bird,hand=self.pictures(i)
        canvas.paste(scene,(x+11,y+48))
        canvas.paste(bird,(x+606,y+48))
        canvas.paste(hand,(x+606,y+214))
        d=ImageDraw.Draw(canvas)
        chip(d,x+21,y+58,'床侧')
        chip(d,x+614,y+56,'俯视 · 右小腿')
        if tick in self.fingers:
            d.rectangle((x+606,y+214,x+929,y+375),outline=RED,width=3)
            chip(d,x+614,y+222,'夹指相交',RED,BG)
        else:
            chip(d,x+614,y+222,'夹口')
        ended=common>=self.end
        title=PHASE.get(phase,phase)
        grasp=next((c for c in reversed(self.contacts) if tick>=c['tick']),None)
        if grasp and grasp['probe_end'] and tick<grasp['probe_end']:title='试提验抓'
        if ended:title=f'定格 {self.end}  ·  '+stop_label(r)
        txt(d,x+16,y+23,self.g,26,self.color,True)
        txt(d,x+75,y+22,TITLES[self.index],23,LIGHT,True)
        txt(d,x+481,y+23,title,20,RED if ended and not r['passed'] else LIGHT,True,'mm',295)
        if tick in self.times and not v['count'][i] and not ended:mark='空爪调用网络';fg=RED
        elif r['knee_tick'] and tick>=r['knee_tick']:
            mark='接管通过' if r['primary'] else '接管未通过'
            fg=MINT if r['primary'] else RED
        elif ended:mark='未到接管';fg=MUTED
        else:mark='接管前';fg=MUTED
        txt(d,x+921,y+22,mark,20,fg,True,'rm')
        if grasp:
            c=grasp;part='首抓' if c['grasp']==1 else '重抓'
            pre=tag(c['old_ids'])
            result=pre
            if c['probe_end']:
                verdict='试提中' if tick<c['probe_end'] else '拒判' if c['reject'] else tag(c['new_ids'])
                result=pre+' → '+verdict
            late='  已松开' if len(self.rel)>=c['grasp'] and tick>=self.rel[c['grasp']-1] else ''
            display=f"{part}记录   实 {tag(c['actual_ids'])}    判 {result}"+late
            verified=c['probe_end'] is not None and tick>=c['probe_end']
            mismatch=c['actual_ids']!=(c['new_ids'] if verified else c['old_ids'])
            wrong=mismatch or (verified and c['reject'])
            txt(d,x+16,y+401,display,20,RED if wrong else LIGHT,True,'lm',573)
            amount=(f"夹入 {c['insert_mm']:+.2f}   法向距离 {c['abs_slot_mm']:.2f} mm" if c['span'] else '目标边未跨双点')
            txt(d,x+919,y+401,amount,19,AMBER,True,'rm',324)
        else:
            txt(d,x+16,y+401,'闭合前   ·   空爪',20,MUTED,True)
            txt(d,x+919,y+401,f"当前夹口   {v['gap'][i]*1000.:.1f} mm",19,MUTED,True,'rm')
        d.line((x+15,y+423,x+924,y+423),fill='#385062',width=1)
        def stage(key):
            rec=self.states.get(key)
            if rec and tick>=rec['tick']:
                ok=rec['stable']
                return ('稳' if ok else '未稳')+f" {r[key+'_pct']:.1f}%",MINT if r[key+'_safe'] else RED
            return ('未达' if ended else '待测'),MUTED
        for j,k in enumerate(['S1','S2']):
            txt(d,x+248+j*180,y+448,k,18,MUTED,True)
            val,col=stage(k)
            txt(d,x+285+j*180,y+448,val,19,col,True)
        txt(d,x+16,y+448,f"右小腿覆盖  {self.count[i]/94:.1f}%",19,LIGHT,True)
        hit=r['first_intersection']
        second=r['first_finger']
        line='未见相交'
        if hit is not None and tick>=hit:
            line=f'首次相交 {hit}'
            if second is not None and second<=tick:line+=f"   夹指碰被 {second}"
        txt(d,x+918,y+448,line,18,RED if line!='未见相交' else MUTED,True,'rm',305)

class Scene:
    def __init__(self,root,tag):
        self.p=root
        self.name=root.name
        self.branches=[Branch(root/g) for g in GROUPS]
        self.record=read(root/'G0'/'condition.json')['scene']
        self.end=max(b.end for b in self.branches)
        self.tag=tag

    def render(self,tick):
        im=Image.new('RGB',(1920,1080),BG)
        d=ImageDraw.Draw(im)
        txt(d,22,34,'H1',31,MINT,True)
        txt(d,87,34,'掀被与回盖',29,LIGHT,True)
        txt(d,278,34,self.name.upper(),25,LIGHT,True)
        txt(d,457,34,self.tag,23,AMBER,True,width=520)
        txt(d,1040,34,'同步仿真复盘    ·    真实绑定仅用于标注',20,MUTED,False)
        txt(d,1897,34,f'{tick:04d} 步     {tick/120:.3f} s',25,LIGHT,True,'rm')
        d.rectangle((20,65,1899,68),fill='#2d4456')
        d.rectangle((20,65,20+1878*(tick-1440)/max(1,self.end-1440),68),fill=MINT)
        for i,b in enumerate(self.branches):
            x,y=14+951*(i%2),79+477*(i//2)
            d.rounded_rectangle((x,y,x+939,y+467),8,PANEL)
            b.paint(im,x,y,tick)
        txt(d,24,1050,'实 / 判为执行与估计的材料编号    ·    目标边最浅夹入 0–12 mm，法向允许偏差 2 mm',18,MUTED)
        txt(d,1894,1050,'俯视蓝为覆盖，绿为露出    ·    S1 掀开    S2 盖回    ·    物理 120 Hz    画面 24 帧/秒',18,MUTED,False,'rm')
        return im

def make(p,label,out,preview=()):
    path=out/(p.name+'.mp4')
    meta=path.with_suffix('.json')
    out.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    if not preview and meta.exists():
        assert sha(path)==read(meta)['file']['sha256']
        print('verified',path,flush=True)
        return
    movie=Scene(p,label)
    print('ready',p.name,movie.end,round(time.monotonic()-start,2),flush=True)
    if preview:
        for t in preview:
            if t<=movie.end:
                loc=out/f'{p.name}_{t}.jpg'
                movie.render(t).save(loc,quality=95,subsampling=0)
                print('preview',loc,round(time.monotonic()-start,2),flush=True)
        return
    tmp=out/(p.name+'.part.mp4')
    enc=encoder(tmp,threads=2,crf=18,rate=24)
    timeline=range(1440,movie.end+1,5)
    assert movie.end==timeline[-1]
    holds=48
    try:
        for j,tick in enumerate(timeline):
            im=movie.render(tick)
            enc.stdin.write(im.tobytes())
            if j%120==0:print('frame',j,'of',len(timeline),round(time.monotonic()-start,2),flush=True)
        for _ in range(holds):enc.stdin.write(im.tobytes())
        enc.stdin.close()
        assert enc.wait()==0
    finally:
        if enc.poll() is None:enc.kill()
    tmp.replace(path)
    info=probe(path,len(timeline)+holds)
    dump(meta,dict(key=p.name,label=label,source=sha(__file__),file=info,bytes=path.stat().st_size,rate=24,
        tick0=1440,tick1=movie.end,stride=5,hold_frames=holds,seconds=time.monotonic()-start,
        runs={g:sha(p/g/'complete.json') for g in GROUPS}))
    print('complete',p.name,info['sha256'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('key')
    p.add_argument('label')
    p.add_argument('--preview',nargs='+',type=int)
    p.add_argument('--dev',action='store_true')
    a=p.parse_args()
    root=Z/('dev/gpilot' if a.dev else 'formal')/a.key
    assert a.key in (['tr00'] if a.dev else [s['id'] for s in read(Z/'placements.json')['rows']])
    dest=Z/('preview' if a.preview or a.dev else 'media')
    with lock(dest/(a.key+'.lock')):make(root,a.label,dest,a.preview)
