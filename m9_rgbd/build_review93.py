"""Build the repository's offline review page. No external assets or services.
Usage: python -B m9_rgbd/build_review93.py   (from the repository root)
"""
import argparse,csv,json,hashlib,os
from pathlib import Path
from summarize93 import read_csv,get,GROUPS
D=Path(__file__).resolve().parent

def keep(row,names):
    return {k:row[k] for k in names.split()}

def payload(root,folder,all_movies=False):
    s=root/'summary'
    slots=get(root/'placements.json')['rows']
    runs=get(s/'episodes.json')
    closes=get(s/'closes.json')
    info=get(root/'freeze.json')
    keys=list(dict.fromkeys(r['key'] for r in runs))
    films=read_csv(s/'movies.csv')
    selected=[v['key'] for v in films if all_movies or int(v['featured'])]
    assert all((root/'media'/(x+'.mp4')).is_file() for x in selected)
    slots=[r for r in slots if r['id'] in keys]
    traces=[]
    tracefile=s/'online/probe_traces.json'
    if tracefile.is_file():
        for r in get(tracefile):
            x=r['snapshot']
            vals=[]
            for entry in x['series']:
                vals.append([entry['tick'],entry['rise'],entry['top']['signal'],entry['head']['signal']])
            traces.append(dict(key=r['key'],g=x['grasp'],t=vals,
                top=x['motion_details']['top']['status'],head=x['motion_details']['head']['status']))
    stats=[]
    for r in read_csv(s/'offline/keyframes.csv'):
        row=keep(r,'pool scope grasp step mode version n scenes')
        for k in ('midpoint','approach_abs','normal_abs','height_abs','angle','normal','approach','target60'):
            row[k]=[float(r[k+'_median']),float(r[k+'_p95'])]
        stats.append(row)
    plates=read_csv(s/'plates.csv')
    for r in plates:
        r['raw']=(root/'overlays'/r['name']/'kinect_top_rgb.png').exists()
    def load(name):return read_csv(s/(name+'.csv'))
    # The matched rows cover the last observation before closing, with the
    # recorded target and tool. S1 without a close is retained in the CSV.
    selected_rows=[keep(r,'key source grasp tick mode executed midpoint height_abs normal_abs approach_abs angle')
                   for r in load('online/matched_frames') if r['step']=='track']
    windows=[keep(r,'key group stage rms_mm_s rms_extent_mm max_extent_mm limit_rms_mm_s limit_rms_extent_mm limit_max_extent_mm worst_material_id')
             for r in load('online/settling')]
    hits=load('online/onsets') if (s/'online/onsets.csv').is_file() else []
    crossing=load('online/cross')
    for hit in hits:
        line,=[x for x in crossing if all(hit[k]==x[k] for k in ('key','group','grasp','tick'))]
        hit.update(keep(line,'min_abs_x_mm max_abs_x_mm all_outside_width any_tip_plane depth_max_mm'))
    return dict(path=folder,commit=info['commit'],seal=hashlib.sha256((root/'freeze.json').read_bytes()).hexdigest(),
         slots=slots,films=selected,plates=plates,traces=traces,
         cases={r['category']:r['first'] for r in load('cases')},groups=load('groups'),
         pairs=[r for r in load('pairs') if r['metric'] in ('primary','strict','second_actual','passed')],
         runs=runs,closes=closes,stats=stats,sequence=load('online/sequence'),confusion=load('confusion'),
         rescans=load('online/rescan') if (s/'online/rescan.csv').is_file() else [],
         jaw=load('online/jaw'),cuts=load('online/jaw_sections'),cad=load('online/jaw_cad'),
         section=get(s/'online/jaw_traces.json'),flat=get(s/'online/jaw.json')['flat_mm'],
         timing=load('timing_episodes'),insertion=load('online/insertion'),edge_cuts=load('online/slots'),matched=selected_rows,onsets=hits,windows=windows)

def make(root,out,all_movies=False):
    data=payload(root,Path(os.path.relpath(root,out.parent)).as_posix(),all_movies)
    assert len(data['runs'])==80 and len(data['slots'])==20 and len(data['stats'])==192
    assert len(data['timing'])==80 and len(data['sequence'])==80
    assert len(data['insertion'])==len(data['edge_cuts'])==len(data['closes'])==len(data['jaw'])==len(data['section']['cloth'])
    assert len(data['matched'])==4*len(data['closes'])
    assert len(data['windows'])==sum(1+r['s1_reached']+r['s2_reached'] for r in data['runs'])
    if all_movies:assert len(data['films'])==20
    page=render(data)
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_bytes(page.encode('utf-8'))
    print('Review',out,len(data['films']),'movies',len(data['plates']),'overlays',len(page),'characters')

def render(data):
    template=(D/'review.template.html').read_text(encoding='utf-8')
    assert template.count('@@RECORDS@@')==1
    values=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    return template.replace('@@RECORDS@@',values)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,default=D/'evidence')
    parser.add_argument('--out',type=Path,default=D/'review.html')
    parser.add_argument('--all-movies',action='store_true')
    args=parser.parse_args()
    make(args.base.resolve(),args.out.resolve(),args.all_movies)
