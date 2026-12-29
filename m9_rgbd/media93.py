"""Replay the finite set of completed quartets. Nothing here advances physics."""
import argparse,subprocess,os
from pathlib import Path
from common9 import Z,dump,read,sha,table,rows
from queue9 import lock
from evaluate93 import GROUPS
from film93 import make as film
from overlay93 import make as plate
import film93,overlay93
TITLE='同初态四组对照   ·   无扰动'
CORE=('gain','loss','G0_empty_fp','G2-G1_gain','G2-G1_loss','G3-G2_gain','G3-G2_loss',
      'probe_fixed_fp','probe_fixed_fn','second_actual','head_clean_regrasp_gain','head_clean_regrasp_loss','passed','G0_bound','G2_hit_before_handoff')
MEDIA=Z/'media'
BASE=Z/'formal'
S=Z/'summary'
PNG=Z/'overlays'

def keys():
    return [s['id'] for s in read(Z/'placements.json')['rows']]

def released():
    chosen={r['category']:r['first'] for r in rows(S/'cases.csv')}
    movies=list(dict.fromkeys(chosen[k] for k in CORE if chosen.get(k)))
    if not movies:movies=keys()[:1]
    for category in ('second_reached','probe_rejected_fp','probe_rejected_tp'):
        if chosen.get(category) and chosen[category] not in movies and len(movies)<5:movies.append(chosen[category])
    return chosen,movies

def ready(k):
    return (Z/'attempts'/k/'pairs.json').exists() and all((BASE/k/g/'complete.json').exists() for g in GROUPS)

def video(k):
    assert ready(k)
    src=BASE/k
    assert len(read(Z/'attempts'/k/'pairs.json'))==6
    with lock(MEDIA/(k+'.lock')):
        film(src,TITLE,MEDIA)
        meta=read(MEDIA/(k+'.json'))
        assert meta['source']==sha(film93.__file__) and meta['label']==TITLE
        assert meta['runs']=={g:sha(src/g/'complete.json') for g in GROUPS}
        assert meta['file']['sha256']==sha(MEDIA/(k+'.mp4'))
        assert meta['tick1']==max(read(src/g/'complete.json')['result']['last'] for g in GROUPS)
        assert int(meta['file']['nb_frames'])==1+(meta['tick1']-1440)//5+meta['hold_frames']
        print('movie checked',k,meta['bytes'],flush=True)
    return meta

def poster(k,meta):
    # Unedited frame zero of this H.264 file, for browsers preloading metadata only.
    frame=MEDIA/(k+'.jpg')
    if not frame.exists():
        tmp=MEDIA/(k+'.temp.jpg')
        subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-xerror','-threads','1','-i',
            str(MEDIA/(k+'.mp4')),'-frames:v','1','-q:v','2','-y',str(tmp)],check=True)
        tmp.replace(frame)
    from PIL import Image
    with Image.open(frame) as im:
        assert im.size==(meta['file']['width'],meta['file']['height'])
        im.verify()
    return sha(frame)

def stills(chosen,movies):
    data=read(S/'closes.json')
    selected=[]
    def add(k,g,n):
        if not k:return
        if not any(c['key']==k and c['group']==g and c['grasp']==n for c in data):return
        row=(k,g,n)
        if row not in selected:selected.append(row)
    for tag in ('gain','loss','G0_empty_fp','G2-G1_gain','G2-G1_loss'):
        k=chosen.get(tag)
        if tag=='G0_empty_fp':add(k,'G0',1)
        elif k:
            for g in GROUPS[:3]:add(k,g,1)
    for tag in ('G3-G2_gain','G3-G2_loss','probe_fixed_fp','probe_fixed_fn','probe_rejected_tp','probe_rejected_fp'):
        k=chosen.get(tag)
        if not k:continue
        for c in data:
            if c['key']==k and c['group']=='G3' and c['old']!=c['new']:add(k,'G3',c['grasp'])
    for tag in ('second_reached','second_actual','passed'):
        k=chosen.get(tag)
        for g in GROUPS:add(k,g,2)
    for tag in ('head_clean_regrasp_gain','head_clean_regrasp_loss'):
        for g in ('G1','G2'):add(chosen.get(tag),g,2)
    add(chosen.get('G0_bound'),'G0',1)
    add(chosen.get('G2_hit_before_handoff'),'G2',1)
    if not selected:add(movies[0],'G0',1)
    out=[]
    for k,g,n in selected:
        name=f'{k}_{g}_close{n}'
        plate(BASE/k/g,n,PNG)
        ref=read(PNG/name/'evidence.json')
        assert all(sha(PNG/name/f)==h for f,h in ref['png'].items()) and len(ref['png'])==4
        out.append(dict(key=k,group=g,grasp=n,tick=ref['tick'],name=name,source=sha(overlay93.__file__),
            png=sha(PNG/(name+'.png')),proof=sha(PNG/name/'evidence.json')))
    table(S/'plates.csv',out)
    return out

def main():
    p=argparse.ArgumentParser()
    choice=p.add_mutually_exclusive_group(required=True)
    choice.add_argument('--ready',action='store_true',help='only quartets complete on entry')
    choice.add_argument('--keys',nargs='+')
    choice.add_argument('--all',action='store_true',help='all 20 full films and selected overlays')
    choice.add_argument('--selected',action='store_true',help='only the first case in each priority class')
    p.add_argument('--overlays-only',action='store_true')
    a=p.parse_args()
    if a.ready or a.keys:
        work=a.keys if a.keys else [k for k in keys() if ready(k)]
        for k in work:
            assert k in keys()
            if not a.overlays_only:poster(k,video(k))
        return
    chosen,movies=released()
    if not a.overlays_only:
        catalogue=[]
        for k in (keys() if a.all else movies):
            v=video(k)
            catalogue.append(dict(key=k,featured=int(k in movies),rank=movies.index(k)+1 if k in movies else None,
                 categories=' '.join(t for t,z in chosen.items() if z==k),bytes=v['bytes'],end=v['tick1'],
                 seconds=v['file']['duration'],n=v['file']['nb_frames'],sha256=v['file']['sha256'],meta=sha(MEDIA/(k+'.json')),
                 poster=poster(k,v)))
        table(S/'movies.csv',catalogue)
    stills(chosen,movies)
    print('selected',*movies)
if __name__=='__main__':main()
