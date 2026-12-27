"""Continuous, clocked M8 review films and same-tick snapshots.

All 19 original takes are available on the server. Git carries a subset of the
movies plus compact, full-precision 3-D keyframes for every comparison episode.
"""
import argparse,hashlib,json,shutil,subprocess,base64
from concurrent.futures import ProcessPoolExecutor
from film8 import *
from pair8 import pair

HERE=Path(__file__).resolve().parent
LABELS={'S0':'初始落稳','close1':'首次闭合','lift':'抬起','pull':'向膝拉','release1':'首次松开',
        'S1':'掀开落稳','close2':'二次闭合','foot':'拉向脚端','drape':'垂下','release2':'盖回松开',
        'S2':'盖回落稳','last':'末帧','peak':'形状误差峰值','action_peak':'动作偏差峰值'}

def name(ep):
    if ep=='teacher/tr00':return 'demo'
    scene,group=ep.split('/')[-2:]
    return (scene+'-'+group).lower()

def get_plan(trial=False):
    if trial:
        root=R/'trial/val-corrected01'
        ex=[('示范预览','teacher/tr00'),('动作预览','pretest/online/va02/C')]
        paths=[R/'trial/isolation-b1/demo',root]
        return [dict(slug=name(ep),ep=ep,title=s,public=True,pool='demo' if j==0 else 'validation',
                  source=str(paths[j]),trial=True) for j,(s,ep) in enumerate(ex)]
    rr=episodes('comparison')
    peaks=[r for r in rows(folder('comparison')/'peaks.csv') if r['method']=='rgb']
    worst=max(peaks,key=lambda r:float(r['mean']))['episode']
    peak=max(peaks,key=lambda r:float(r['worst_mm']))['episode']
    subjects={'teacher/tr00':'二次闭合示范','formal/ab02/B':'成功 · 网络',
              'formal/ab02/C':'成功 · 网络 + MPPI','formal/ab03/B':'二次夹空',
              'formal/ab04/C':'没有可用被边'}
    subjects[worst]=(subjects.get(worst,'')+' · ' if worst in subjects else '')+'回合均值最差'
    assert len(rr)==len(peaks)==18
    ordered=list(subjects)+[r['episode'] for r in rr if r['episode'] not in subjects]
    result=[]
    for ep in ordered:
        pool='demo' if ep=='teacher/tr00' else 'comparison'
        title=subjects.get(ep,'其他对照')
        if ep==peak:title+=' · 单帧最差'
        result.append(dict(slug=name(ep),ep=ep,title=title,public=ep in subjects,
                   pool=pool,source=str(folder(pool)),trial=False))
    return result

def take(job):
    return Take(job['pool'],job['ep'],job['source'],job['trial'])

def prove(p,n,w,h):
    cmd=['ffprobe','-v','error','-select_streams','v','-show_frames','-show_streams',
         '-show_entries','stream=codec_name,r_frame_rate,time_base,width,height,nb_frames,pix_fmt:frame=pts','-of','json',str(p)]
    o=json.loads(subprocess.check_output(cmd))
    s=o['streams'][0]
    assert len(o['streams'])==1 and (s['width'],s['height'])==(w,h)
    assert (s['codec_name'],s['pix_fmt'],s['r_frame_rate'])==('h264','yuv420p','24/1')
    assert int(s['nb_frames'])==len(o['frames'])==n
    num,den=map(int,s['time_base'].split('/'))
    assert all(frame['pts']*num*24==i*den for i,frame in enumerate(o['frames']))
    return dict(frames=n,width=w,height=h,fps=24,bytes=p.stat().st_size,sha256=sha(p),pts='i/24')

def locations(obj):
    by={}
    for k,t in obj.loc.items():
        if k in ('last',) and t in by:continue
        by.setdefault(t,[]).append(k)
    return by

def at_focus(obj,job):
    if '回合均值最差' in job['title']:return obj.loc['peak']
    return obj.loc.get('close2',obj.loc.get('S1',obj.loc.get('close1',obj.loc['peak'])))

def render(job):
    store=R/'trial/webtest' if job['trial'] else R
    root=store/'films'
    slug=job['slug']
    media=store/'evidence/media'
    for f in [root,media]:f.mkdir(exist_ok=True,parents=True)
    obj=take(job)
    spec=dict(episode=job['ep'],run=sha(obj.root/'inference.json'),key=slug,
         scripts={x:sha(E/x) for x in ['film8.py','art8.py','surface8.cc','pair8.py','gallery8.py']})
    record=root/(slug+'-proof.json')
    if record.exists() and read(record)['source']==spec:
        h=read(record)
        if sha(root/(slug+'.mp4'))==h['original']['sha256'] and (not job['public'] or
                (media/(slug+'.mp4')).exists() and sha(media/(slug+'.mp4'))==h['review']['sha256']):
            print('MOVIE_CACHED',slug,flush=True)
            return h
    obj.video(root,slug)
    full=root/(slug+'.mp4')
    result=dict(source=spec,original=prove(full,obj.n,W,H),events=obj.loc)
    if job['public']:
        movie=media/(slug+'.mp4')
        subprocess.run(['ffmpeg','-loglevel','error','-nostdin','-y','-i',str(full),'-an',
          '-vf','scale=1536:912:flags=lanczos','-pix_fmt','yuv420p','-c:v','libx264','-crf','21',
          '-preset','slow','-g','48','-threads','4','-movflags','+faststart',str(movie)],check=True)
        result['review']=prove(movie,obj.n,1536,912)
        shutil.copyfile(root/(slug+'.csv'),media/(slug+'.csv'))
        focus=at_focus(obj,job)
        second=obj.loc.get('close2',obj.loc.get('S1',obj.loc.get('close1',focus)))
        pair(obj,second,media,slug,write_original=slug=='demo')
        for t in set([focus,second,obj.loc['peak']]):
            f=f'{slug}-{t}.jpg'
            shutil.copyfile(root/f,media/f)
        result['focus']=focus
        result['pair']=second
        print('ENCODE_OK',slug,result['review']['bytes'],flush=True)
    dump(record,result)
    return result

def b64(a,kind):
    return base64.b64encode(np.ascontiguousarray(a,dtype=kind).tobytes()).decode('ascii')

def pack(job,proof):
    obj=take(job)
    slug=job['slug']
    dest=R/'trial/webtest' if job['trial'] else R
    events=locations(obj)
    tag=load(R/'visibility'/f"{obj.r['idx']:03d}.npz")
    np.testing.assert_array_equal(tag['tick'],obj.m['tick'])
    series=[]
    phase=obj.m['phase']
    per=np.linalg.norm(obj.q-obj.xyz,axis=-1).mean(1)*1000.
    if proof:
        filmed=rows(dest/'films'/(slug+'.csv'))
        np.testing.assert_allclose([float(r['mean']) for r in filmed],per,rtol=1e-6,atol=1.e-4)
    for j,t in enumerate(obj.m['tick']):
        series.append([round(float(per[j]),3),round(obj.actions[int(t)][0],4) if int(t) in obj.actions else None])
    frames=[]
    for t,labels in sorted(events.items()):
        i=(t-obj.r['first'])//5
        assert obj.m['tick'][i]==t
        q,x=obj.q[i],obj.xyz[i]
        d,vals=frame_stats(x,q,obj.mesh)
        mark=obj.m['ids'][i,:obj.m['count'][i]].tolist()
        key='、'.join([LABELS[k] for k in labels])
        a=obj.actions.get(t)
        rawact=None if a is None else dict(error=a[0],actual=a[1].tolist(),estimate=a[2].tolist(),stage=a[3])
        frames.append(dict(tick=int(t),index=i,events=labels,title=key,phase=str(phase[i]),
                    name=PHASE[str(phase[i])],status=obj.notes.get(t,''),mark=mark,action=rawact,
                    full=[float(v) for v in vals],maximum=int(d.argmax()),
                    vertices=b64(np.stack([q,x]),'<f4'),tags=b64(tag['tag'][i],'u1')))
    focus=at_focus(obj,job)
    public=job['public'] and proof is not None
    stills=False
    if proof is not None and not public:
        media=dest/'evidence/media/frames'
        media.mkdir(parents=True,exist_ok=True)
        for f in frames:
            title=slug+'-'+str(f['tick'])
            with Image.open(dest/'films'/(title+'.jpg')) as board:
                board.resize((1216,722),Image.Resampling.LANCZOS).save(media/(title+'.webp'),quality=84,method=4)
        stills=True
    return dict(stills=stills,slug=slug,label=obj.label,title=job['title'],ep=job['ep'],public=public,
       different=job['pool']!='demo',frames=obj.n,first=obj.r['first'],last=obj.r['last'],
       group=obj.r['group'],passed=obj.r['passed'],mean=float(per.mean()),data=frames,
       curve=series,focus=focus,pair=proof['pair'] if public else None,
       phase_ticks={str(t):k for k,t in obj.loc.items()})

def gallery(args):
    jobs=get_plan(args.trial)
    output=(R/'trial/webtest' if args.trial else R)/'evidence'
    output.mkdir(exist_ok=True,parents=True)
    todo=[j for j in jobs if j['public'] or args.full]
    if args.collect:
        done=[read(output.parent/'films'/(j['slug']+'-proof.json')) for j in todo]
    elif args.workers==1:done=[render(j) for j in todo]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as w:done=list(w.map(render,todo))
    proofs={j['slug']:k for j,k in zip(todo,done)}
    dump(output/'films.json',proofs)
    blob=[pack(j,proofs.get(j['slug'])) for j in jobs]
    index=[{k:v for k,v in x.items() if k not in ('data','curve')} for x in blob]
    dump(output/'gallery.json',index)
    payload=dict(cases=blob,faces=b64(load(A/'mesh.npz')['faces'],'<u2'),
                 ids=IDS.tolist(),units='m',dtype='little-endian f32',version=1)
    payload['calibration']=read(R/'calibration.json')
    (output/'moments.js').write_text('window.M8DATA='+json.dumps(payload,ensure_ascii=False,allow_nan=False,
                 separators=(',',':'))+';\n',encoding='utf-8')
    print('GALLERY_OK',len(jobs),len(done),sum(len(j['data']) for j in blob),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trial',action='store_true',help='layout/debug with teacher and validation only')
    p.add_argument('--full',action='store_true',help='keep full-resolution server films of all 18 comparison episodes')
    p.add_argument('--collect',action='store_true',help='use already rendered, verified takes')
    p.add_argument('--workers',type=int,default=2)
    gallery(p.parse_args())
