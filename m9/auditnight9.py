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

def main(folder):
    for file in ['funnel9.py','checkbranch9.py']:
        proc=subprocess.run([sys.executable,'-B',str(HERE/file)],check=True,capture_output=True)
        print(file,'verified')
    result=rebuild(folder)
    for k,h in load(folder/'snapshot.json')['source'].items():assert sha(HERE/k)==h,k
    film(folder)
    print('Verified the development and supplementary records',result['records'],result['file_count'])
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,default=HERE/'revision')
    x=p.parse_args()
    main(x.input)
