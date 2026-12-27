"""Thin 24 Hz playback table, generated from completed episodes only.
Mesh projection is diagnostic. No synthetic observations in the gaps.
"""
from functools import lru_cache
import csv,gzip,io,os
from pathlib import Path
import numpy as np
from common9 import Z,nominal,read,sha,load
from score import Rays,regions
from queue9 import atomic

@lru_cache(1)
def tools():
    c,m=nominal()
    return Rays(Path(os.environ['M5_LIB'])/'vertical.so'),m['faces'],regions(c)['right_calf']

def sequence(path):
    src=Z/path
    v=load(src/'frames.npz')
    a=load(src/'estimate.npz')
    truth=load(src/'coverage.npz')['count'][::5]
    assert len(truth)==len(v['tick']) and a['tick'][0]==1440
    events=read(src/'observer.json')
    closes={e['tick']:len(e['ids']) for e in events if e['event']=='estimated_close'}
    release={e['tick'] for e in events if e['event']=='estimated_release'}
    coverage={e['tick']:e['fraction'] for e in events if e['event']=='spread_check'}
    checks=read(src/'audit.json')['hits']
    rays,faces,region=tools()
    counts={}
    for kind in ['raw','used']:
        n,_=rays.project(a[kind],faces,region)
        counts[kind]=dict(zip(a['tick'],n))
    if src.name in 'AB':
        idx=(a['tick']-1440)//5
        assert np.array_equal(truth[idx],n)
    for t,c in coverage.items():assert c==counts['used'][t]/9400
    mode,key,g=path.split('/')
    held=0
    for i,tick in enumerate(v['tick']):
        t=int(tick)
        assert t==1440+5*i
        if t in closes:held=closes[t]
        # At release tick the previous grasp still exists in both worlds. The
        # opening motion and constraint removal take effect on the next tick.
        yield dict(test=mode,key=key,group=g,tick=t,phase=str(v['phase'][i]),truth_count=int(truth[i]),
            raw_count=counts['raw'].get(t),used_count=counts['used'].get(t),actual_pins=int(v['count'][i]),
            belief_pins=held,gap_mm=round(1000*float(v['gap'][i]),5),
            tip_x_mm=round(1000*float(v['tip'][i,0,3]),5),
            collisions_last_step=sum(a['start']<=t and a['end']>=max(1440,t-4) for a in checks))
        if t in release:held=0

def timeline(output,rows):
    stamp=sha(Path(__file__))
    data=io.StringIO()
    writer=None
    n=0
    for ep in rows:
        path='/'.join([ep[k] for k in ('test','key','group')])
        p=Z/'measures'/path
        mark=p/'timeline.json'
        table=p/'timeline.csv.gz'
        d=read(mark) if mark.exists() else {}
        if d.get('source')!=ep['receipt'] or d.get('generator')!=stamp or not table.exists() or d.get('sha')!=sha(table):
            buf=io.StringIO()
            block=list(sequence(path))
            w=csv.DictWriter(buf,fieldnames=list(block[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(block)
            table.write_bytes(gzip.compress(buf.getvalue().encode(),mtime=0))
            atomic(mark,dict(generator=stamp,source=ep['receipt'],sha=sha(table)))
        with gzip.open(table,'rt',encoding='utf8',newline='') as s:
            reader=csv.DictReader(s)
            if writer is None:
                writer=csv.DictWriter(data,fieldnames=reader.fieldnames,lineterminator='\n')
                writer.writeheader()
            for r in reader:
                writer.writerow(r)
                n+=1
    (output/'timeline.csv.gz').write_bytes(gzip.compress(data.getvalue().encode(),mtime=0))
    print('TIMELINE',n,'ticks at 24 Hz',flush=True)
