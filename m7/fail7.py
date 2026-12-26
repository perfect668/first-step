"""Failure reel at 0.4 simulation speed. Exact 120 Hz failure ticks are included."""
import os,sys,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from film7 import (Views,SCENE,INK,WHITE,RED,DIM,BG,PHASE,FAIL,SIZE,room_for,views,
                   hit_map,project,pill,text,encoder,probe,COVER,OPENED,read,dump,root)
from common7 import load,sha,table
from measure7 import outcomes


def failures(folder,row):
    if row['passed']:
        return []
    reasons = [(row['first_tick'],row['first_failure'])]
    if row['collision_ticks']:
        # Include first contact of the arm with itself and first blanket contact
        # separately even when the same trial has both.
        pairs = read(folder/'audit.json')['hits']
        seen = set()
        for hit in sorted(pairs,key=lambda a:a['start']):
            k = hit['links'][1]
            if k not in seen:
                reasons.append((hit['start'],'robot_collision'))
                seen.add(k)
    if row['ik_failure']:
        reasons.append((row['last'],'ik'))
    if row['no_regrasp']:
        reasons.append((row['last'],'no_regrasp'))
    if row['empty2']:
        reasons.append((row['last'],'empty2'))
    # Each different reason has a labelled impact frame, even in close succession.
    return sorted(dict.fromkeys(reasons),key=lambda r:r[0])


def list_clips(o,dirs):
    clips = {}
    for src in dirs:
        r = outcomes(src)
        for tick,code in failures(src,r):
            raw = read(src/'record.json')['source']
            index = (r['case'],raw,tick,code)
            if index in clips:
                clips[index]['groups'] += r['group']
                continue
            clips[index] = dict(src=str(src.relative_to(o)),case=r['case'],groups=r['group'],
                      tick=tick,code=code,hash=raw,first_tick=r['first_tick'])
    return list(clips.values())


def sequence(folder,event,row):
    tick = event['tick']
    if tick==1440 and row['timeout_s0']:
        b = load(folder/'settling0.npz')
        m = load(folder/'motion.npz')
        return dict(q=b['q'][::2],tick=np.arange(1380,1441,2),
                   **{k:np.repeat(m[k][:1],31,axis=0) for k in ('j','phase','tip','count','gap')})
    start = max(1440,tick-120)
    start += (tick-start)%2
    times = np.arange(start,min(tick+60,row['last'])+1,2)
    assert tick in times
    with np.load(folder/'raw.npz') as d:
        return {k:d[k][times-1440] for k in ('q','tick','j','phase','tip','count','gap')}


def detail(src,event,row):
    code = event['code']
    if event['tick']==1440 and row['timeout_s0']:
        win = read(src/'states.json')['S0']['window']
        return f"末窗最大位移范围 {win['max_extent_mm']:.2f} mm，速度均方根 {win['rms_mm_s']:.2f} mm/s"
    if code=='robot_collision':
        hit = next(h for h in read(src/'audit.json')['hits'] if h['start']==event['tick'])
        a,b = hit['links']
        target = {'shell':'被面','manikin':'假人','rail':'护栏','bed_cad':'床体'}.get(b,b)
        return f"{a}  ×  {target}    ·    该对共相交 {hit['ticks']} 步"
    if code=='ik':
        if row.get('S2_release') and not row.get('S2_tick'):
            return f"已在第 {row['S2_release']} 步第二次松手，撤出时逆解失败，缺少 S2"
        return '实际动作停止在最后一个可达位置'

    if code=='no_regrasp':
        return '落稳后未找到可达的脚端被边，未执行盖回'
    if code=='empty1':
        return '首次闭合未捕获材料点，六段平移尚未开始'
    if code=='empty2':
        v = row.get('margin_mm')
        return ('闭合时双采样点未跨满夹持区' if v is None else f'闭合捕获余量  {v:+.4f} mm')+'    ·    缺少 S2'
    if code.endswith('coverage'):
        return f"落稳覆盖率  {row[code[:2]]:.2%}    ·    "+('要求 ≤ 20%' if code.startswith('S1') else '要求 ≥ 90%')
    if code.endswith('exposure'):
        return f"其余四区最大误露  {row[code[:2]+'_max_loss']:.2%}    ·    要求 ≤ 10%"
    return '本回合保留至实际停止时刻'


def frames(o,event,n,total,tag=''):
    folder = o/event['src']
    r = outcomes(folder)
    raw = sequence(folder,event,r)
    room = room_for(folder)
    cam = Views(room,raw,(1150,816),(695,399),dict(SCENE,span=2.96))
    xy,cov,mask = project(room,raw)
    hits = hit_map(folder)
    failure = event['tick']
    code = event['code']
    event['hold'] = 18
    event['ticks'] = raw['tick'].tolist()+[int(raw['tick'][-1])]*event['hold']
    desc = detail(folder,event,r)
    for j,v in enumerate(raw['tick']):
        t = int(v)
        im = Image.new('RGB',SIZE,BG)
        d = ImageDraw.Draw(im)
        a,b,c = views(cam,raw,j,xy,mask,hits.get(t,set()))
        im.paste(a,(24,118))
        im.paste(c,(1200,118))
        im.paste(b,(1200,535))
        d.rectangle((0,0,1919,91),fill=INK)
        text(d,24,43,tag or 'M7   /   失败复核',31,'#9ce2db',True)
        text(d,427,44,event['case'].upper()+'     '+(' / '.join(event['groups'])),30,WHITE,True)
        text(d,954,44,f'片段 {n:02d} / {total:02d}     ·     0.4 倍速',23,'#dce8f0',True)
        text(d,1888,43,f'第 {t} 个物理步',30,WHITE,True,'rm')
        label = PHASE.get(str(raw['phase'][j]),str(raw['phase'][j]))
        if code=='no_regrasp' and t==failure:
            label = PHASE['rescan']
        if t<1440:
            label = '初始落稳窗口'
        pill(d,44,138,label,INK,24)
        pill(d,1214,132,f"开度  {raw['gap'][j]*1000:.1f} mm     ·     夹持  {raw['count'][j]} 点",INK,21)
        pill(d,1214,551,f"右小腿覆盖   {cov[j]/9400:.2%}",INK,21)
        if t in hits:
            pill(d,44,197,'检测到表面相交',RED,23)
        if t==failure:
            d.rectangle((24,118,1174,934),outline=RED,width=6)
        mark = '首个失败' if event['first_tick']==failure else '后续失败'
        pill(d,24,966,mark,RED if t>=failure else INK,24)
        text(d,195,984,FAIL[code]+f'    /    第 {failure} 步',29,RED if t>=failure else INK,True)
        text(d,1887,984,desc,24,INK,True,'rm')
        x = lambda v:24+1870*(v-raw['tick'][0])/max(1,raw['tick'][-1]-raw['tick'][0])
        d.line((24,1041,1894,1041),fill='#cedbe3',width=6)
        d.line((24,1041,x(t),1041),fill='#178478',width=6)
        d.line((x(failure),1027,x(failure),1055),fill=RED,width=5)
        yield im.tobytes()
    pill(d,1150,138,'片段末帧',INK,22,right=True)
    frame = im.tobytes()
    for _ in range(event['hold']):
        yield frame


def render_clip(args):
    o,clip,i,n,tag,path = args
    ff = encoder(path,threads=2,crf=18)
    count = 0
    try:
        for data in frames(o,clip,i,n,tag):
            ff.stdin.write(data)
            count += 1
    finally:
        ff.stdin.close()
        rc = ff.wait()
    if rc:
        raise RuntimeError('ffmpeg failure '+str(rc))
    print(clip['case'],clip['groups'],clip['code'],count,flush=True)
    return clip,count


def reel(o,dirs,target,tag=''):
    import tempfile,subprocess,multiprocessing as mp
    target.parent.mkdir(parents=True,exist_ok=True)
    clips = list_clips(o,dirs)
    if not clips:
        return
    # Split by incident; each worker uses the unmodified full-rate trace.
    workers = min(int(os.getenv('M7_RENDER_WORKERS','5')),len(clips))
    with tempfile.TemporaryDirectory(dir=target.parent) as d:
        tmp = Path(d)
        jobs = [(o,c,i+1,len(clips),tag,tmp/f'clip{i:02d}.mp4') for i,c in enumerate(clips)]
        with mp.get_context('spawn').Pool(workers) as pool:
            results = pool.map(render_clip,jobs)
        manifest = tmp/'list.txt'
        manifest.write_text(''.join("file '"+j[-1].name+"'\n" for j in jobs))
        subprocess.run(['ffmpeg','-nostdin','-y','-loglevel','error','-f','concat','-i',str(manifest),
                        '-c','copy','-movflags','+faststart',str(target)],check=True)
    clips = []
    count = 0
    for clip,n in results:
        clip['frame'] = count
        clip['time_s'] = count/24
        clip['end_frame'] = count+n-1
        clip['impact_frame'] = count+clip['ticks'].index(clip['tick'])
        clips.append(clip)
        count += n
    meta = probe(target,count)
    dump(target.with_suffix('.json'),dict(clips=clips,**meta))
    table(target.with_suffix('.csv'),[{k:v for k,v in r.items() if k!='ticks'} for r in clips])


if __name__=='__main__':
    o = root()
    folders = [o/'formal'/k/a for k in read(o/'freeze.json')['keys'] for a in 'ABC']
    reel(o,folders,o/'media/failures.mp4')
