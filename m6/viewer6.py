"""Compile one self-contained offline HTML viewer with local video and no web dependencies."""
import json
from pathlib import Path
import sys
import numpy as np
from lock6 import read


def publish(dest):
    report = read(dest/'report.json')
    payload = {k:v for k,v in report.items() if k not in ('regions','contrast')}
    payload['cases'] = {}
    for pair in report['pairs']:
        name = pair['case']
        records = {}
        for side in 'AB':
            folder = dest/name/side
            ev = read(folder/'events.json')
            releases = [e['tick'] for e in ev if e['event']=='release']
            closes = [e['tick'] for e in ev if e['event']=='close']
            count = np.load(folder/'coverage.npz')['count'][::5].tolist()
            window = read(folder/'states.json')['S0']['window']
            hits = np.load(folder/'intersections.npz')
            steps = hits['tick'][(hits['first_face']>=0).any(1)]
            records[side] = dict(release=releases,close=closes,count=count,window=window,
                                 hit=int(steps[0]) if len(steps) else None)
        payload['cases'][name] = records
    body = json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    source = Path(__file__).with_name('viewer.html').read_text(encoding='utf8')
    assert source.count('__PAYLOAD__')==1
    (dest/'index.html').write_text(source.replace('__PAYLOAD__',body.replace('<','\\u003c')),encoding='utf8')


if __name__=='__main__':
    publish(Path(sys.argv[1]))
