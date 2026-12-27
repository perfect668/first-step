"""One command for the two post-M9 packages. No Linux-only dependencies."""
import csv,json,gzip,io,subprocess,sys,argparse
from pathlib import Path
import numpy as np
from checkbranch9 import load,sha,jaw,equal
from summaryfit9 import rebuild

HERE=Path(__file__).resolve().parent

def film(v):
    d=HERE/'diagnosis'
    media=d/'media'
    rev={};files={}
    for entry in json.loads(gzip.decompress((v/'records/development.json.gz').read_bytes())):
        r=json.loads(entry['source'])
        p=r['row']['source']
        rev[p]=r['witness']['geometry']
        files.update({p+'/'+k:b['sha256'] for k,b in r['files'].items()})
    for line in csv.DictReader(io.StringIO((d/'branch_files.csv').read_bytes().decode())):
        path=line['path']
        if path in files:assert files[path]==line['sha256']
        files[path]=line['sha256']
    for a in load(d/'branches.json')['rows']:
        p=a['data']['path']
        if p in rev:assert a['closed']==rev[p]['closed']
        rev[p]=a
    meta=load(media/'ab01_first.json')
    f=media/'ab01_first.mp4'
    assert meta['video']['sha256']==sha(f)
    assert meta['source']==sha(HERE/'triptych9.py')
    assert len({r['state'] for r in meta['cases']})==1 and len(meta['cases'])==3
    assert int(meta['video']['nb_frames'])==meta['last']-meta['first']+1+meta['hold_frames']==181
    assert meta['hz']==120 and meta['display_hz']==24
    for i in meta['cases']:
        p=i['path']
        for name,label in [('initial.json','state'),('motion.npz','motion'),('q120.zst','q'),
                  ('estimate.npz','estimate'),('complete.json','receipt')]:
            assert files[p+'/'+name]==i[label]
        a=rev[p]['closed']
        assert a['tick']==i['t']==meta['last'] and a['capture']['ids']==i['held'] and a['inferred']['ids']==i['judged']
        for key,u in [('actual','actual'),('pred','estimate')]:
            x=jaw(a[u],np.array(a['tip']))
            equal(i[key],[[x['depth_minus_mm'],x['y_minus_mm']],[x['depth_plus_mm'],x['y_plus_mm']]])
    print('Video verified against the three recorded closures and their file inventory.')

def pairfilm(v,folder):
    """Validate all three slow-motion closures against the original executed episodes."""
    k='s92_0003'
    meta=load(folder/(k+'.json'))
    assert meta['key']==k and meta['slow_before']==95 and meta['first']==1440 and meta['last']==7975
    assert meta['hz']==120 and meta['display_hz']==24
    assert meta['holds']=={'1815':72,'5420':72,'7975':72}
    count=sum(t%5==0 or 0<=1815-t<=95 or 0<=5420-t<=95 for t in range(1440,7976))+sum(meta['holds'].values())
    film=meta['video']
    assert int(film['nb_frames'])==count==1676 and film['sha256']==sha(folder/(k+'.mp4'))
    assert film['r_frame_rate']=='24/1' and film['codec_name']=='h264'
    assert film['width']==1920 and film['height']==1080 and abs(float(film['duration'])-count/24)<.0001
    for name,h in meta['source'].items():assert sha(HERE/name)==h
    assert len(meta['stills'])==7 and len(meta['cases'])==2
    for name,h in meta['stills'].items():assert sha(folder/name)==h
    rec={}
    for entry in json.loads(gzip.decompress((v/'records/batch_000.json.gz').read_bytes())):
        p=json.loads(entry['source'])
        if p['row']['key']==k:rec[p['row']['mode']]=p
    assert {b['mode'] for b in meta['cases']}==set(rec)=={'stock','fit'}
    for side in meta['cases']:
        record=rec[side['mode']]
        r=record['row']
        w=record['witness']
        assert side['path']==r['source'] and side['last']==r['last_tick']
        for key,label in [('first_hit','first_hit'),('passed','passed'),('S1','S1_pct'),('S2','S2_pct')]:
            assert r[label]==side[key]
        for name,h in side['files'].items():assert h==record['files'][name]['sha256']
        closures=[e for e in w['held'] if e['event']=='close']
        assert len(side['closures'])==len(closures)==len(w['est'])
        for j,b in enumerate(side['closures']):
            act=closures[j]; est=w['est'][j]
            pref=('pinch_','regrip_')[j]
            assert b['t']==act['tick']==est['tick']==r[pref+'close_tick']
            assert b['edge']==[r[pref+'edge'],r[pref+'adjacent']]
            assert act['ids']==b['bound'] and est['ids']==b['judged']
            assert b['rgb'] in {v['rgb'] for v in w['camera'] if v['tick']==b['t']}
            equal(act['T'],b['tip'])
            equal(est['T'],b['tip'])
            for key,seg,code in [('actual','true_segment','true_'),('estimated','estimated_segment','est_')]:
                pos=jaw(b[seg],np.array(b['tip']))
                equal(b[key],[[pos['depth_'+s+'_mm'],pos['y_'+s+'_mm']] for s in ('minus','plus')])
                for component in ('depth_minus_mm','y_minus_mm','depth_plus_mm','y_plus_mm'):
                    equal(pos[component],r[pref+code+component])
    print('Supplementary film verified',count,'frames, including both first closures and the failed regrasp.')

def main(folder):
    for file in ['funnel9.py','checkbranch9.py']:
        proc=subprocess.run([sys.executable,'-B',str(HERE/file)],check=True,capture_output=True)
        print(file,'verified')
    result=rebuild(folder)
    for k,h in load(folder/'snapshot.json')['source'].items():assert sha(HERE/k)==h,k
    film(folder)
    pairfilm(folder,HERE/'diagnosis/media')
    print('Verified the development and supplementary records',result['records'],result['file_count'])
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,default=HERE/'revision')
    x=p.parse_args()
    main(x.input)
