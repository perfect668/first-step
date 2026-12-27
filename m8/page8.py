"""Build the self-contained, offline HTML viewer beside the film and keyframe files."""
from pathlib import Path
import os, argparse, csv, json

CODE=Path(__file__).resolve().parent

def coerce(v):
    if v=='':return None
    try:return int(v)
    except ValueError:
        try:return float(v)
        except ValueError:return v

def series(path):
    with path.open(encoding='utf-8',newline='') as f:
        return [{k:coerce(v) for k,v in r.items()} for r in csv.DictReader(f)]

def build(dest,trial=None):
    base=trial or dest/'comparison'
    for item in ['moments.js','films.json','gallery.json','media']:
        assert (dest/item).exists(),item
    names=['geometry','actions','action_steps','visibility','scan','coverage','threshold']
    numbers={k:series(base/(k+'.csv')) for k in names}
    numbers['trial']=bool(trial)
    raw=json.dumps(numbers,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    (dest/'numbers.js').write_text('window.M8NUMBERS='+raw+';\n',encoding='utf-8',newline='\n')
    html=(CODE/'review8.html').read_text(encoding='utf-8')
    for k,name in [('STYLE8','ui8.css'),('APP8','ui8.js'),('RENDER8','raster8.js'),('HAND8','hand8.js')]:
        token='/* '+k+' */'
        assert html.count(token)==1
        html=html.replace(token,(CODE/name).read_text(encoding='utf-8'))
    (dest/'index.html').write_text(html,encoding='utf-8',newline='\n')
    print('VIEWER_OK',dest,len(raw))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dest',type=Path,default=Path(os.environ['R'])/'evidence' if 'R' in os.environ else CODE/'evidence')
    p.add_argument('--trial',type=Path,help='developer only, use a preliminary validation score directory')
    a=p.parse_args()
    build(a.dest,a.trial)
