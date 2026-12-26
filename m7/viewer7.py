"""Build an offline viewer from final evidence. No network requests, no inferred outcomes."""
import argparse,json,csv
from pathlib import Path
from common7 import HERE,read,load,root


def rows(p):
    with p.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def event_marks(p):
    events = read(p/'events.json')
    marks = []
    counts = {'close':0,'release':0}
    for evt in events:
        token = evt['event']
        if token in counts:
            k = counts[token]
            s = {'close':['首次闭合','二次闭合'],'release':['首次松爪','盖回松爪']}[token][k]
            counts[token] += 1
            marks.append([s,evt['tick']])
        if token=='rescan':
            marks.append(['重新选点',evt['tick']])
    for name,data in read(p/'states.json').items():
        marks.append([name+(' 落稳' if data['stable'] else ' 超时'),data['tick']])
    return sorted(marks,key=lambda x:x[1])


def bundle(e,partial=False):
    c = e/'cameras'
    result = dict(keys=[],scenes={},failure=[],video=read(c/'keyframes/review.json'),
                  pilot=read(c/'first_episode.json'),swap=read(c/'replacement.json'),
                  mount=read(c/'mounts.json'),report=None)
    d = e/'development'
    if (d/'pinch.json').is_file():
        result['grip'] = dict(sections=read(d/'pinch.json'),cells=rows(d/'alignment_summary.csv'),
                              insert=rows(d/'insertion_summary.csv'))
    if partial:
        return result
    result['cropped'] = (c/'closures/views.csv').is_file()
    report = result['report'] = read(e/'report.json')
    freeze = read(e/'freeze.json')
    result['keys'] = freeze['keys']
    result['inventory'] = read(c/'summary.json')['control']
    result['models'] = {name:read(e.parent/'models/models.json')[name] for name in
                      ('bc',freeze['selected']['name'],freeze['ablation']['name'])}
    result['main'] = freeze['selected']['name']
    result['blind'] = freeze['ablation']['name']
    if (e/'media/failures.json').is_file():
        result['failure'] = read(e/'media/failures.json')['clips']
    if (e/'closeups/index.csv').is_file():
        result['closeups'] = rows(e/'closeups/index.csv')
    table = rows(e/'results.csv')
    contact = rows(e/'intersection_spans.csv')
    grasp = rows(e/'grasp_depth.csv')
    result['release_plot'] = (e/'release.png').is_file()
    result['forecast'] = read(e/'one_step.json')
    forecasts = rows(e/'one_step.csv')
    for key in result['keys']:
        content = read(e/'media'/(key+'.json'))
        info = dict(key=key,frames=int(content['nb_frames']),scene=content['scene'],
                    hold=content['hold_only'],modes=[],mppi={},
                    contact=[r for r in contact if r['case']==key],
                    grasp=[r for r in grasp if r['case']==key])
        for g in 'ABC':
            p = e/'formal'/key/g
            r, = [v for v in table if v['case']==key and v['group']==g]
            cover = load(p/'coverage.npz')['count'][::5].tolist()
            m = load(p/'motion.npz')
            ticks = m['tick'][::5].tolist()
            assert len(cover)==len(ticks)
            assert ticks[-1]==int(r['last'])
            phases = m['phase'][::5]
            transitions = [[i,str(ph)] for i,ph in enumerate(phases) if i==0 or ph!=phases[i-1]]
            info['modes'].append(dict(outcome=r,coverage=cover,phase=transitions,marks=event_marks(p)))
            if g=='C' and (p/'iterations.csv').is_file():
                for item in rows(p/'iterations.csv'):
                    info['mppi'][item['tick']] = {k:item[k] for k in
                        ['valid','stopped','network_calls','delta_mm','fallback','higher','reference_cost','mixed_cost']}
        for r in forecasts:
            if r['case']==key:
                info['mppi'][r['tick']].update({k:r[k] for k in
                    ('end','abs_pp','rms64_mm','predicted_count','observed_count')})
        result['scenes'][key] = info
    # Open the first case with the most recorded S2 states regardless of pass/fail.
    result['default_case'] = max(result['keys'],key=lambda k:sum(
        bool(r['outcome'].get('S2')) for r in result['scenes'][k]['modes']))
    assert len(result['keys'])==report['attempted']
    return result


def build(dest,partial=False):
    obj = bundle(dest,partial)
    template = (HERE/'review7.html').read_text(encoding='utf8')
    content = json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/')
    assert template.count('__M7_DATA__')==1
    text = template.replace('__M7_DATA__',content)
    (dest/'index.html').write_text(text,encoding='utf8',newline='\n')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--evidence',type=Path)
    p.add_argument('--partial',action='store_true')
    z = p.parse_args()
    build(z.evidence or root()/'bundle/m7/evidence',z.partial)
