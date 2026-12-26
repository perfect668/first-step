"""A metric X=0 cross section, using the real CAD and tr00's two close events."""
import numpy as np
from fig7 import Canvas,NAVY,MUTED,TEAL,RED,rows
from common7 import root,read,teacher,load,dump
from motion import Kinematics
from screen import Entry
from assets import visuals
from grip_pose7 import targets

INK = '#191e25'
ORANGE = '#d66700'
XMIN,XMAX,YMAX = -3.,7.,3.6


def cut(tri):
    # Native Cartesian mesh plane. Horizontal distance inside is -tool Z (mm).
    av = np.asarray(tri,dtype=float).reshape(-1,3,3)
    bv = np.roll(av,-1,axis=1)
    good = (av[:,:,0]<0)!=(bv[:,:,0]<0)
    t = good.sum(1)
    assert np.isin(t,[0,2]).all()
    a,b = av[good],bv[good]
    x = (a-a[:,0:1]/(b[:,0:1]-a[:,0:1])*(b-a))[:,[2,1]]
    return (x*[-1.,1.]).reshape(-1,2,2)


def finger_slices(c):
    kin = Kinematics(c)
    screen = Entry(c,kin)
    result = []
    for key,v,_ in visuals(kin.r):
        if key in ('R_gripper_link1','R_gripper_link2'):
            T = screen.base[key]
            x = v.reshape(-1,3)@T[:3,:3].T+T[:3,3]
            result.append(cut(x*1000.))
    screen.close()
    assert len(result)==2
    return result


def panel(canvas,x,y,lines,cloth,bound):
    # 50 px per mm on both axes. Use scanline parity for the CAD interiors.
    from PIL import Image,ImageDraw
    w,h = 1000,720
    scale = w/(XMAX-XMIN)
    U = lambda z:(z-XMIN)*scale
    V = lambda z:(YMAX-z)*scale
    layer = Image.new('RGB',(w,h),'#f2f6f8')
    d = ImageDraw.Draw(layer)
    for k in range(-2,8):
        d.line([(U(k),0),(U(k),h)],fill='#dae4e9',width=2)
    for k in range(-3,4):
        d.line([(0,V(k)),(w,V(k))],fill='#dae4e9',width=2)
    for line in lines:
        a,b = line.transpose(1,0,2)
        for iy in range(h):
            row = YMAX-(iy+.5)/scale
            seen = (a[:,1]<row)!=(b[:,1]<row)
            x0,y0 = a[seen].T
            x1,y1 = b[seen].T
            u = np.sort(U(x0+(row-y0)/(y1-y0)*(x1-x0)))
            for s,e in u.reshape(-1,2):
                if e>=0 and s<w:
                    d.line((s,iy,e,iy),fill=INK,width=1)
    for iy in range(0,h,22):
        d.line((U(0),iy,U(0),iy+12),fill='#41908c',width=4)
    for seg in cloth:
        d.line([(U(pt[0]),V(pt[1])) for pt in seg],fill=ORANGE,width=9)
    u,v = U(bound[0]),V(bound[1])
    d.ellipse((u-15,v-15,u+15,v+15),fill=ORANGE,outline='white',width=4)
    canvas.im.paste(layer,(x*2,y*2))
    for k in [-2,0,2,4,6]:
        canvas.text(x+U(k)/2,y+380,str(k),16,TEAL if not k else MUTED,k==0,'mm')
    canvas.text(x+491,y+380,'mm',15,MUTED,False,'rm')


def section(out):
    src = teacher('tr00')
    walls = finger_slices(read(src/'config.json'))
    mesh = load(src/'mesh.npz')
    close = [v for v in read(src/'events.json') if v['event']=='close']
    first = rows(out/'insertion.csv')
    second = rows(out/'alignment.csv')
    c = Canvas(1740,1260)
    c.text(42,51,'被边夹进去了多少？',36,NAVY,True)
    c.text(1698,54,'H1 右夹爪     /     TR00     ·     工具中心截面  X = 0',22,MUTED,True,'rm')
    c.text(42,105,'沿被边的两个检测点相距 16 mm。下图从侧面看指间的布，向右为夹入方向，横纵比例相同。',22,MUTED)
    c.block(41,142,70,162,INK,3)
    c.text(84,151,'夹指 CAD',19)
    c.line([(261,151),(300,151)],ORANGE,5)
    c.dot(280,151,6,ORANGE)
    c.text(316,151,'被面截线与边缘',19)
    c.line([(530,140),(530,149)],TEAL,3)
    c.line([(530,155),(530,164)],TEAL,3)
    c.text(549,151,'指尖入口  0 mm',19)
    c.text(1696,151,'指间距 4 mm    ·    橙线粗细不表示实际厚度',20,MUTED,False,'rm')
    result,arrays = [],dict(left=walls[0],right=walls[1])
    with np.load(src/'frames.npz') as states:
        ticks,points = states['tick'],states['q']
    for row,e in enumerate(close):
        i, = np.flatnonzero(ticks==e['tick'])
        q = points[i].astype(float)
        a,b = e['ids']
        T0 = np.array(e['T'])
        T1 = T0.copy()
        T1[:3,3] += .002*T1[:3,2]
        T2, = [T for f,z,_,T in targets(q,mesh,e['ids'],T0[:3,:3]) if f==0. and z==1.]
        for j,T in enumerate((T0,T1,T2)):
            site = row+1
            x,y = 26+j*568,192+row*484
            tag = ['实际闭合','原位再进 2 mm','重新居中至 1 mm'][j]
            if j==2:
                check, = [r for r in second if r['case']=='tr00' and int(r['grasp'])==site
                          and float(r['blend'])==0 and float(r['depth_mm'])==1.]
                ok = check['feasible_pose']=='True'
            else:
                check, = [r for r in first if r['case']=='tr00' and int(r['grasp'])==site
                          and float(r['offset_mm'])==j*2]
                ok = check['screened']=='True'
            p = (q-T[:3,3])@T[:3,:3]*1000.
            line = cut(p[mesh['faces']])
            edge = p[a]+(p[b]-p[a])*(-p[a,0]/(p[b,0]-p[a,0]))
            mark = np.array([-edge[2],edge[1]])
            section_id = f'g{site}_{j}'
            arrays[section_id+'_T'] = T
            arrays[section_id+'_cloth'] = line
            arrays[section_id+'_bound'] = mark
            c.block(x,y,x+551,y+467)
            c.text(x+24,y+41,('首抓' if row==0 else '重抓')+'   /   '+tag,21,NAVY,True)
            c.text(x+527,y+41,f'{mark[0]:.2f} mm',22,TEAL if ok else RED,True,'rm')
            panel(c,x+25,y+66,walls,line,mark)
            label = ('记录' if j==0 else ('静态通过' if ok else '有穿插'))
            c.block(x+412,y+82,x+509,y+116,TEAL if ok else RED,5)
            c.text(x+460,y+99,label,16,'white',True,'mm')
            result.append(dict(grasp=site,tick=int(ticks[i]),variant=tag,screen=ok,center_mm=float(mark[0])))
    c.text(40,1199,'首列取自物理步 1815 和 4175。后两列只改变冻结场景中的夹爪位姿，未重新拉被，也未验证承载或防滑能力。',21,MUTED)
    c.text(40,1236,'入口至被边圆点的水平距离为中心夹入深度。三维检查还包含截面外的几何和进爪路径。',19,MUTED)
    c.save(out/'pinch.png')
    dump(out/'pinch.json',result)
    np.savez_compressed(out/'pinch.npz',**arrays)
    print([(r['grasp'],r['screen'],round(r['center_mm'],3)) for r in result],flush=True)


if __name__=='__main__':
    section(root()/'bundle/m7/evidence/development')
