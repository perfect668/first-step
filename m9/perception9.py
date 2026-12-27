"""Post-run visual explanation of a false-positive pinch. Every drawing uses actual 3D data."""
import argparse,os,sys,multiprocessing as mp,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from common9 import Z,TOP,FILES,load,read,sha,dump,array_sha
from optics7 import Render,settings
from film7 import room_for,project,encoder,probe
from appearance7 import Rig
from shots import raster,paint
from render import View,blanket
from replay import text
from queue9 import lock

BG='#102633';FG='#f0f6f7';DIM='#bed0d7';GRN='#81dfc4';ORANGE='#ffb475';BLUE='#9fc1f8';RED='#ff9b84'
VIEW=dict(eye=[1.44,3.9,3.2],center=[-.03,-.08,.84],span=2.9)
COLS=[GRN,ORANGE,BLUE]
CROP="""import sys,numpy as np,cv2,json
from input8 import image392
cv2.setNumThreads(1)
a=np.frombuffer(sys.stdin.buffer.read(),dtype='u1').reshape(1080,1920,3)
sys.stdout.buffer.write(image392(a,json.load(open(sys.argv[1]))).tobytes())
"""
def crop(rgb):
    b=subprocess.check_output([os.environ['TRAIN_PY'],'-Bc',CROP,str(FILES['calibration'])],
        input=memoryview(rgb).cast('B'),env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    return np.frombuffer(b,np.uint8).reshape(392,392,3)

class Observation:
    def __init__(self,p):
        proof=read(p/'complete.json')
        for k in ('frames.npz','estimate.npz','network.npz','acquire.json','observer.json','events.json'):
            assert sha(p/k)==proof['files'][k]
        self.w=load(p/'frames.npz')
        self.a=load(p/'estimate.npz')
        self.net=load(p/'network.npz')
        self.ticks=t=self.net['tick']
        assert p.name=='C' and p.parent.name=='m9_00' and np.all(np.diff(t)==5)
        self.frames=idx=(t-1440)//5
        self.obs=ix=np.searchsorted(self.a['tick'],t)
        assert np.array_equal(self.a['tick'][ix],t)
        self.room=room_for(p)
        self.rig=Rig(self.room,self.w['j'],self.w['gap'])
        self.lens=Render(p,settings(),self.w)
        self.view=View(self.room,(925,462),'overview',override=VIEW)
        self.thumb=View(self.room,(566,392),'overview',override=dict(VIEW,span=2.70))
        self.meshes=[self.w['q'][idx],self.a['used'][ix],self.a['raw'][ix]]
        self.cov=np.stack([project(self.room,{'q':q})[1] for q in self.meshes])/94.
        ctrl={x['tick']:x for x in read(p/'observer.json') if x['event']=='observation'}
        self.ids=[ctrl[j]['grip']['ids'] for j in t]
        assert all(list(a)==[1395,1426] for a in self.ids)
        assert np.all(self.w['count'][idx]==0)
        self.delta=np.linalg.norm(self.meshes[1]-self.meshes[0],axis=2)*1000
        self.cost=self.delta.mean(1)
        self.residual=self.delta[:,self.ids[0]].mean(1)
        np.testing.assert_array_equal(self.cov[0],load(p/'coverage.npz')['count'][idx]/94.)
        self.path=p
    def scene(self,i,u):
        view=self.thumb if u==2 else self.view
        cloth=blanket(self.room,self.meshes[u][i])
        robot,_=self.rig.world(self.frames[i])
        shadow=view.shadow.copy()
        for obj in [cloth,*robot]:raster(view,obj,view.cache,shadow,1)
        return paint(view,[cloth,*robot],shadow)
    def compose(self,i):
        t=int(self.ticks[i]);j=self.frames[i];ii=self.obs[i]
        rgb=self.lens.frame(j,t,self.meshes[0][i],[TOP])[TOP][0]
        assert array_sha(rgb)==self.a['rgb'][ii]
        roi=crop(rgb)
        assert array_sha(roi)==self.a['crop'][ii]
        img=Image.new('RGB',(1920,1080),BG)
        d=ImageDraw.Draw(img)
        text(d,28,40,'M9-00    /    丙',28,GRN,True)
        text(d,282,40,'夹空后，控制器看到的被子',35,FG,True)
        text(d,1037,40,'掀被网络接管段   ·   3 倍慢放',23,DIM)
        text(d,1890,40,f'物理步 {t}      仿真时间 {(t-1440)/120:.3f} s',23,FG,True,'rm')
        d.line((30,77,1890,77),'#3e5968',4)
        d.line((30,77,30+1860*i/(len(self.ticks)-1),77),GRN,4)
        for u,x in enumerate([26,969]):
            text(d,x+2,109,['实际执行世界','控制器当前估计'][u],26,COLS[u],True)
            text(d,x+244,109,['夹爪未绑定被子','按估计夹点约束当前帧'][u],20,DIM)
            text(d,x+916,109,f'右小腿覆盖   {self.cov[u,i]:.1f}%',23,FG,True,'rm')
            img.paste(self.scene(i,u),(x,136))
        text(d,27,631,'顶视 RGB  /  392 × 392',24,FG,True)
        text(d,443,631,'M8 原始重建',24,BLUE,True)
        text(d,1004,631,f'覆盖   {self.cov[2,i]:.1f}%',22,FG,True,'rm')
        img.paste(Image.fromarray(roi),(26,658))
        img.paste(self.scene(i,2),(442,658))
        x=1038
        d.rounded_rectangle((x,618,1893,1050),radius=9,fill='#1a3745')
        text(d,x+25,653,'右小腿覆盖率',24,FG,True)
        for n,(k,cl) in enumerate(zip(['实际','控制器估计','原始重建'],COLS)):
            a=x+298+n*183
            d.line((a,653,a+27,653),cl,5)
            text(d,a+38,653,k,20,cl,True)
        y=lambda v:900-v*1.88
        x0=x+90;x1=1856
        kx=lambda k:x0+(x1-x0)*k/(len(self.ticks)-1)
        for c in [0,50,100]:
            d.line((x0,y(c),x1,y(c)),'#43616d',1)
            text(d,x0-10,y(c),str(c)+'%',18,DIM,False,'rm')
        for j in [0,24,48,72,96]:
            text(d,kx(j),922,f'+{j//24} s',17,DIM,False,'mm')
        for n in (2,1,0):
            pts=[(kx(k),y(f)) for k,f in enumerate(self.cov[n,:i+1])]
            if i:d.line(pts,COLS[n],width=4,joint='curve')
            a,b=pts[-1]
            d.ellipse((a-4,b-4,a+4,b+4),fill=COLS[n])
        text(d,x+25,966,f'估计网格平均偏差   {self.cost[i]:.1f} mm',22,FG,True)
        text(d,1860,966,f'同号夹点平均偏差   {self.residual[i]:.1f} mm',22,ORANGE,True,'rm')
        text(d,x+25,1017,'夹点偏差比较估计与真实的 1395、1426 号点。覆盖率为事后投影。',20,DIM)
        return img

def initialize(p):
    global rec
    os.nice(5)
    rec=Observation(p)

def frame(i):return rec.compose(i).tobytes()

def make(p,workers,preview):
    dest=Z/'media/normal'
    dest.mkdir(exist_ok=True,parents=True)
    v=Observation(p)
    key='m9_00_observation'
    stamps=[2130,2510,2680]
    out=dest/(key+'.mp4')
    receipt=out.with_suffix('.json')
    if preview:
        v.compose(list(v.ticks).index(2510)).save(dest/(key+'_preview.jpg'),quality=96)
        return
    if receipt.exists():
        assert sha(out)==read(receipt)['video']['sha256']
        return
    temp=out.with_name(key+'.tmp.mp4')
    n=len(v.ticks)
    with mp.get_context('spawn').Pool(workers,initializer=initialize,initargs=(p,)) as pool:
        ff=encoder(temp,threads=2,crf=16,rate=24)
        try:
            for i,data in enumerate(pool.imap(frame,range(n),chunksize=1)):
                if v.ticks[i] in stamps:
                    Image.frombytes('RGB',(1920,1080),data).save(dest/(key+'_'+str(v.ticks[i])+'.jpg'),
                                                            quality=95,subsampling=0)
                for _ in range(3):ff.stdin.write(data)
                if i%15==0:print('OBS',i,n,v.ticks[i],flush=True)
        finally:
            ff.stdin.close()
            assert ff.wait()==0
    check=probe(temp,3*n)
    temp.replace(out)
    meta=dict(case='m9_00',group='C',condition='normal',video=check,view=VIEW,matched_rgb8=n,matched_crop=n,
         source=sha(p/'complete.json'),first=int(v.ticks[0]),last=int(v.ticks[-1]),stride=5,repeats=3,
         coverage_keys=['true','used','raw'],coverage_pct=v.cov,ticks=v.ticks,pin_ids=v.ids[0],
         estimate_error_mm=v.cost,pin_error_mm=v.residual)
    dump(receipt,meta)
    print('OBSERVATIONS READY',n,check,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    with lock(Z/'locks/observation-c.lock'):make(Z/'normal/m9_00/C',args.workers,args.preview)
