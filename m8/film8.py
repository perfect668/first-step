"""True 24 Hz, same-episode RGB, two projections, two 3-D meshes and material error."""
import json,subprocess,time,argparse,hashlib
from study8 import *
from art8 import *
from input8 import project
from decode8 import ordered
from sample7 import Sample
from streams7 import rawreader

W,H=1920,1140
X=(40,664,1288)
PW=592
PHASE=dict(S0='初始落稳',lower='降低手臂',approach='接近被边',align='对准被边',
    narrow='收窄夹口',close='首次闭合',lift_edge='起提被边',clear_rim='越过床沿',
    to_knee='拉向膝部',turn='转向',place='放下被角',let_go='首次松爪',clear_fold='离开折边',
    withdraw='撤离床面',stand_by='返回待机',settle_S1='掀开后落稳',reorient='调整朝向',
    reach_fold='接近折边',insert='插入夹指',refine='对准折边',reclose='二次闭合',
    free_fold='提起折边',spread='铺展被子',to_foot='拉向脚端',drape='垂下被边',
    release='盖回松爪',clear_foot='撤出夹爪',park='返回待机',settle_S2='盖回后落稳')
PHASE['return']='撤回手臂'
LEGEND={'A':'规则','B':'动作网络','C':'动作网络 + MPPI','Z':'无扰动','D':'在线示范'}

def label(d,x,y,i,title,tag,c=INK):
    number(d,x+1,y,f'{i:02d}',21,c)
    put(d,x+43,y-2,title,24,INK,True)
    put(d,x+PW-1,y-2,tag,17,MID,False,'rm')

def canvas(info):
    im=Image.new('RGB',(W,H),BG)
    d=ImageDraw.Draw(im)
    d.rectangle((0,0,W-1,96),INK)
    d.rounded_rectangle((40,23,115,73),10,fill='#bbf3df')
    number(d,77,48,'M8',29,INK,True,'mm')
    put(d,139,44,'单帧被面重建',36,PAPER,True)
    line(d,395,29,395,68,'#587087')
    put(d,423,45,info,24,'#e1eaf1',False)
    label(d,X[0],137,1,'顶视原图','Kinect V2    /    RGB',OBS)
    label(d,X[1],137,2,'真值网格','同一时刻   ·   局部',TRUTH)
    label(d,X[2],137,3,'预测网格','单帧输入   ·   局部',EST)
    label(d,X[0],544,4,'真值侧视','原始材料编号',TRUTH)
    label(d,X[1],544,5,'预测侧视','同一视角与比例',EST)
    label(d,X[2],544,6,'材料点误差','展开坐标   ·   分段色阶   /   mm',ORANGE)
    panel(d,X[2],577,PW,316,8)
    put(d,1306,597,'脚端',16,MID)
    put(d,1584,597,'靠机器人一侧',16,MID,False,'mm')
    put(d,1862,597,'头端',16,MID,False,'rm')
    bar(im,1306,842,556)
    panel(d,40,916,1840,136,12)
    for x in [277,513,746,984,1230]:
        line(d,x,939,x,1029)
    for x,s in zip([66,302,536,769,1009],['全被面均值','全被面 P95','近侧边均值','脚端边均值','策略 64 点均值']):
        put(d,x,948,s,19,MID)
    return im

def frame_stats(xyz,gt,mesh):
    dist=np.linalg.norm(xyz-gt,axis=1)*1000
    return dist,[dist.mean(),np.quantile(dist,.95),dist[mesh['near']].mean(),
                       dist[mesh['foot']].mean(),dist[IDS].mean()]

def draw(base,frame,cal,phase,tick,ix,n,gt,pred,mesh,mark,change=None,note=None):
    im=base.copy()
    d=ImageDraw.Draw(im)
    put(d,1233,44,PHASE[phase],31,'#bbf3df',True,'rm')
    number(d,1556,48,f'TICK  {tick:05d}     /     {(tick-1440)/120:05.2f} s',23,PAPER,True,'rm')
    number(d,1878,48,f'{ix+1:03d}   /   {n:03d}     24 Hz',22,'#d2deeb',False,'rm')
    im.paste(Image.fromarray(cv2.resize(frame,(592,333),interpolation=cv2.INTER_AREA)),(X[0],164))
    im.paste(overlay(frame,gt,cal,False),(X[1],164))
    im.paste(overlay(frame,pred,cal,True),(X[2],164))
    im.paste(surface(gt,mesh['faces'],False),(X[0],577))
    im.paste(surface(pred,mesh['faces'],True),(X[1],577))
    dist,vals=frame_stats(pred,gt,mesh)
    heat(im,1306,619,556,205,dist,mark)
    d=ImageDraw.Draw(im)
    for i,(x,val) in enumerate(zip([65,301,535,768,1008],vals)):
        number(d,x,1000,f'{val:.1f}',43,EST if i==0 else INK)
        number(d,x+137,1004,'mm',19,MUTE,False)
    if change is not None:
        delta,true,predicted,stage=change
        put(d,1258,948,'下步动作偏差    /    '+PHASE[stage],19,MID)
        number(d,1258,1002,f'{delta:.2f}  mm',36,ORANGE)
        for j,(name,value,c) in enumerate([('真值',true,TRUTH),('预测',predicted,EST)]):
            put(d,1512,981+32*j,name,17,c,True)
            put(d,1566,985+32*j,' '.join(f'{v:+5.2f}' for v in value),18,INK,False,'lm','mono')
        number(d,1809,951,'X, Y, Z    /    mm',16,MID,False,'rm')
    else:
        put(d,1258,948,'当前时刻',19,MID)
        put(d,1258,997,note or '无动作网络输出',27,ORANGE if note else INK,True)
        put(d,1517,999,'此时无动作网络输出' if note else '仅核对本帧的三维形状',20,MID)
    footnote='投影含遮挡点    ·    ' + ('白圈为仿真绑定处    ·    ' if len(mark) else '')+'误差按同编号顶点计算'
    put(d,41,1087,footnote,19,MID)
    put(d,1879,1087,'仿真临时标定     /     仅离线比较单步动作',19,MID,False,'rm')
    line(d,41,1120,1879,1120,STROKE,5)
    line(d,41,1120,41+round(1838*(ix+1)/n),1120,EST,5)
    return im,vals

def tag_for(r):
    if r['episode']=='teacher/tr00':return 'TR00    /    教师示范'
    return r['scene'].upper()+'    /    '+r['group']+'   '+LEGEND[r['group']]+'    /    '+('M7 通过' if r['passed'] else 'M7 未通过')

class Take:
    def __init__(self,pool,episode,source=None,trial=False):
        self.pool=pool
        self.root=Path(source) if source else folder(pool)
        rr=episodes(pool)
        r=self.r=next(r for r in rr if r['episode']==episode)
        self.path=camdir(episode)
        self.xyz=np.load(self.root/'prediction.npy','r')[bounds_in(r,rr[0]['start'])]
        self.q=np.load(R/'truth.npy','r')[indices(r)]
        self.mesh=load(A/'mesh.npz')
        self.cal=read(R/'calibration.json')
        self.m=load(self.path/'labels/state.npz')
        self.n=r['n']
        self.label=tag_for(r)
        if trial:self.label+='    /    训练中预览'
        self.base=canvas(self.label)
        self.actions={}
        if (self.root/'action_steps.csv').exists():
            for s in rows(self.root/'action_steps.csv'):
                if s['episode']==episode and s['method']=='rgb':
                    self.actions[int(s['tick'])]=(float(s['error_mm']),
                        *[np.array([float(s[k+'_'+x+'_mm']) for x in 'xyz']) for k in ('true','pred')],s['phase'])
        self.loc={}
        self.events=read(O/episode/'events.json')
        for k,item in read(O/episode/'states.json').items():self.loc[k]=int(item['tick'])
        for what in ('close','release'):
            ticks=[z['tick'] for z in self.events if z['event']==what]
            for j,t in enumerate(ticks):self.loc[what+str(j+1)]=t
        self.notes={}
        for item in self.events:
            if item['event']=='rescan' and not item['selected']:self.notes[item['tick']]='无可行重抓点'
            if item['event']=='close' and not item['ids']:
                self.notes[item['tick']]='首次夹空' if item['tick']==self.loc.get('close1') else '二次夹空'
        for stage,name in [('lift_edge','lift'),('to_knee','pull'),('to_foot','foot'),('drape','drape')]:
            valid=np.flatnonzero(self.m['phase']==stage)
            if len(valid):self.loc[name]=int(self.m['tick'][valid[-1] if name=='lift' else valid[len(valid)//2]])
        if self.actions:self.loc['action_peak']=max(self.actions,key=lambda t:self.actions[t][0])
        self.loc['last']=r['last']
        self.loc['peak']=int(self.m['tick'][np.linalg.norm(self.q-self.xyz,axis=2).mean(1).argmax()])
    def paint(self,i,rgb):
        m=self.m
        mark=m['ids'][i,:m['count'][i]]
        t=int(m['tick'][i])
        assert t==self.r['first']+5*i
        return draw(self.base,rgb,self.cal,str(m['phase'][i]),t,i,self.n,self.q[i],self.xyz[i],
                    self.mesh,mark,self.actions.get(t),self.notes.get(t))
    def at(self,tick):
        idx=(tick-self.r['first'])//5
        assert idx in range(self.n) and self.m['tick'][idx]==tick
        rgb=Sample(self.path).picture(TOP,idx)
        return self.paint(idx,rgb)[0]
    def video(self,out,name):
        out.mkdir(parents=True,exist_ok=True)
        events=list(set(self.loc.values()))
        begin=time.perf_counter()
        cmd=['ffmpeg','-v','error','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
            '-r','24','-i','pipe:0','-an','-pix_fmt','yuv420p','-c:v','libx264','-preset','medium','-crf','16',
            '-g','24','-threads','4','-vf','scale=out_color_matrix=bt709','-colorspace','bt709',
            '-color_trc','bt709','-color_primaries','bt709','-movflags','+faststart',str(out/f'{name}.mp4')]
        st=[]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for i,frame in ordered(self.path/'observations/kinect_top_rgb.mp4',self.n):
                page,vals=self.paint(i,frame)
                t=int(self.m['tick'][i])
                if t in events:
                    page.save(out/f'{name}-{t}.jpg',quality=94,subsampling=0)
                s=page.tobytes()
                st.append(dict(frame=i,tick=t,phase=str(self.m['phase'][i]),mean=float(vals[0]),p95=float(vals[1]),
                      near=float(vals[2]),foot=float(vals[3]),policy=float(vals[4]),rgb=hashlib.sha256(frame).hexdigest(),
                      board=hashlib.sha256(s).hexdigest()))
                proc.stdin.write(s)
                if i%120==0:print(name,i,self.n,round(time.perf_counter()-begin,1),flush=True)
            proc.stdin.close()
            assert proc.wait()==0
        table(out/f'{name}.csv',st)
        dump(out/f'{name}.json',dict(name=name,episode=self.r['episode'],frames=self.n,ticks=self.loc,
                group=self.r['group'],scene=self.r['scene'],passed=self.r['passed'],
                sha256=sha(out/f'{name}.mp4'),fps=24,first=self.r['first'],last=self.r['last'],elapsed=time.perf_counter()-begin))
        print('MOVIE_OK',name,self.n,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('pool',choices=['demo','comparison','validation'])
    a.add_argument('episode')
    a.add_argument('--source',type=Path)
    a.add_argument('--out',type=Path,default=A/'media')
    a.add_argument('--name',default='demo')
    a.add_argument('--preview',action='store_true')
    a.add_argument('--tick',type=int)
    p=a.parse_args()
    p.out.mkdir(parents=True,exist_ok=True)
    obj=Take(p.pool,p.episode,p.source,p.preview)
    if p.tick is None:obj.video(p.out,p.name)
    else:
        dest=p.out/f'{p.name}-{p.tick}.jpg'
        obj.at(p.tick).save(dest,quality=95,subsampling=0)
        print(dest,flush=True)
