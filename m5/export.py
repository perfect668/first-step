"""Make a self-contained light review from the immutable server trajectory files."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
CASES = ('main', 'plus20', 'minus20', 'miss', 'short')
REGIONS = ('other_calf', 'right_thigh', 'left_thigh', 'trunk')
KEEP = ('config.json', 'events.json', 'states.json', 'scores.json', 'result.json',
        'audit.json', 'windows.npz', 'coverage.npz', 'intersections.npz',
        'support.json', 'support_checks.npz', 'strain.json', 'strain.npz')
RAW = ('raw.npz', 'mesh.npz', 'settling0.npz', 'masks.npz')


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_rows(p, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with p.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def data_files(src, dst, shared, events):
    for f in KEEP:
        shutil.copyfile(src/f, dst/f)
    if (src/'probe.json').exists():
        shutil.copyfile(src/'probe.json', dst/'probe.json')
    with np.load(src/'masks.npz') as masks:
        common = {k: masks[k] for k in masks if k.endswith('_xyz') or k == 'faces'}
        if not shared:
            shared.update(common)
        for k, value in common.items():
            np.testing.assert_array_equal(shared[k], value)
        np.savez_compressed(dst/'masks.npz', **{k: masks[k] for k in masks if k not in common})
    with np.load(src/'raw.npz') as data:
        motion = {k: data[k] for k in data if k not in ('q', 'v')}
        np.savez_compressed(dst/'motion.npz', **motion)
        # Save complete geometry at decision points, not just chosen endpoints.
        ticks = sorted({e['tick'] for e in events
                        if e['event'] in ('scan', 'close', 'release', 'rescan', 'state')})
        q = data['q']
        # A linear element cannot extend past the most headward of its vertices.
        # If this simple bound is inconclusive, project only the affected frames.
        x_min = q[:,:,0].min(axis=1)
        cut = read(src/'config.json')['face_end_x']
        overlap = x_min<=cut
        head = np.zeros(len(q), np.int32)
        if overlap.any():
            from score import regions, Rays
            face = regions(read(src/'config.json'))['face']
            rays = Rays(src.parent/'lib/vertical.so')
            head[overlap],_ = rays.project(q[overlap],shared['faces'],face)
        np.savez_compressed(dst/'face.npz', tick=motion['tick'], x_min_m=x_min, covered=head)
        np.savez_compressed(dst/'contacts.npz', tick=ticks, q=q[ticks-motion['tick'][0]])
        if (src/'probe.json').exists():
            ids = read(src/'probe.json')['material_ids']
            np.savez_compressed(dst/'probe_trace.npz', tick=motion['tick'], ids=ids, xyz=q[:, ids])
    return motion


def metrics(name, folder):
    states, scores, result = [read(folder/(fn+'.json')) for fn in ('states','scores','result')]
    summary = dict(case=name, y_mm=result['shift_mm'], passed=result['passed'],
                   stop_reason=next(iter(result['reasons']), ''),
                   effective_pinches=sum(bool(a) for a in result['closed']), releases=result['released'])
    with np.load(folder/'face.npz') as trace:
        summary['peak_face_points'] = int(trace['covered'].max())
        summary['min_x_m'] = float(trace['x_min_m'].min())
    rows = []
    losses = []
    for key in ('S0', 'S1', 'S2'):
        summary[key+'_tick'] = summary[key+'_stable'] = summary[key+'_pct'] = None
        if key not in states:
            continue
        s = states[key]
        summary[key+'_tick'] = s['tick']
        summary[key+'_stable'] = s['stable']
        summary[key+'_pct'] = 100*scores[key]['right_calf']['fraction']
        if key in ('S0','S2'):
            for field in ('median_mm','p95_mm'):
                summary[key+'_'+field] = scores[key]['right_calf'].get(field)
        summary[key+'_face_points'] = scores[key]['face']['covered']
        if key != 'S0':
            for part in REGIONS:
                loss = scores[key][part]['exposed']
                summary[key+'_'+part+'_loss_pct'] = None if loss is None else 100*loss
                if loss is not None:
                    losses.append((100*loss, key, part))
    if losses:
        summary['max_loss_pct'], summary['at_stage'], summary['region'] = max(losses)
    for key, s in states.items():
        for part, stats in scores[key].items():
            rows.append(dict(case=name, state=key, tick=s['tick'], stable=s['stable'],
                             part=part, **stats))
    return summary, rows


def summarize(root, dst):
    media = dst/'media'
    media.mkdir()
    for p in sorted((root/'figures').glob('*.png')):
        shutil.copyfile(p, media/p.name)
    for f in ('locked.json', 'environment.txt', 'timeout_trace.npz'):
        if (root/f).exists():
            shutil.copyfile(root/f, dst/f)
    if (root/'provenance').is_dir():
        shutil.copytree(root/'provenance', dst/'provenance')
    raw = {}
    shared = {}
    summaries, regions, timeline, videos = [], [], [], {}
    for name in CASES:
        src, folder = root/name, dst/name
        folder.mkdir()
        for f in RAW:
            raw[name+'/'+f] = sha(src/f)
        ev = read(src/'events.json')
        motion = data_files(src, folder, shared, ev)
        ticks = motion['tick']
        count = np.load(folder/'coverage.npz')['count']
        total = int(np.load(folder/'coverage.npz')['total'])
        video = src/'media'/(name+'.mp4')
        if video.is_file():
            for p in (video, video.with_suffix('.json')):
                shutil.copyfile(p, media/p.name)
            videos[name] = dict(ticks=ticks[::5].tolist(), counts=count[::5].tolist(), total=total,
                                bound=motion['count'][::5].tolist())
        row, detail = metrics(name, folder)
        if name in CASES[:3]:
            summaries.append(row)
        regions.extend(detail)
        labels = []
        for e in ev:
            if e['event'] not in ('state','scan','rescan','close','release','stage','stopped'):
                continue
            j = int(e['tick']-ticks[0])
            selected = e.get('selected')
            if isinstance(selected, dict):
                selected = selected['i']
            entry = dict(case=name, event=e['event'], label=e.get('name',e.get('phase','')),
                         first_tick=e.get('first',e['tick']), tick=e['tick'],
                         seconds=j/120, frame_index=j//5 if video.is_file() else None,
                         covered=int(count[j]), total=total, binding_count=int(motion['count'][j]),
                         material=' '.join(map(str,e.get('ids',[]))), selected=selected,
                         first_open_tick=e.get('first_open_tick'))
            timeline.append(entry)
            if e['event'] in ('state','close','release'):
                labels.append(entry)
        if name in videos:
            videos[name]['labels'] = labels
    np.savez_compressed(dst/'regions.npz', **shared)
    write_rows(dst/'results.csv', summaries)
    write_rows(dst/'regions.csv', regions)
    write_rows(dst/'timeline.csv', timeline)
    (dst/'raw_sha256.json').write_text(json.dumps(raw, indent=2)+'\n')
    payload = json.dumps(dict(videos=videos, results=summaries), separators=(',',':'), allow_nan=False)
    html = (HERE/'viewer.html').read_text(encoding='utf-8')
    assert html.count('/*RESULTS*/null') == 1
    (dst/'index.html').write_text(html.replace('/*RESULTS*/null',payload), encoding='utf-8')
    sums = {str(f.relative_to(dst)): sha(f) for f in sorted(dst.rglob('*')) if f.is_file()}
    (dst/'sha256.json').write_text(json.dumps(sums,indent=2)+'\n')
    print(len(sums), 'review files + manifest')


if __name__ == '__main__':
    base = Path(sys.argv[1]).resolve()
    target = base/'review' if len(sys.argv)==2 else Path(sys.argv[2]).resolve()
    if target.exists():
        raise FileExistsError(f'{target} already exists. Preserve the original review.')
    with tempfile.TemporaryDirectory(dir=base) as temp:
        folder = Path(temp)/'review'
        folder.mkdir()
        summarize(base,folder)
        folder.rename(target)
    print(target)
