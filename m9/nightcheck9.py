"""Verify the server's time fences, queue receipts and log export offline."""
import csv,gzip,hashlib,io,json,argparse
from pathlib import Path
from datetime import datetime
HERE=Path(__file__).resolve().parent
END=1798416000
def read(p):return json.loads(p.read_bytes())
def sig(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def utc(t):return datetime.fromisoformat(t).timestamp()

def verify(base,preview=False):
    d=base/'night'
    q=read(d/'supervisor.json')
    obs=read(d/'observation.json')
    pg=read(base/'progress.json')
    from sunrise9 import NEXT
    raw=read(d/'supervisor_progress.json')
    assert all(pg[k]==v for k,v in raw.items())
    assert pg['manual_after_deadline']==NEXT
    if not preview:assert pg['resume']==NEXT
    cmd=read(d/'next.json')
    snap=read(base/'revision/snapshot.json')
    smoke=read(d/'test.json')
    assert len(smoke)==2 and smoke[0]['timeout'] and smoke[0]['status']!=0
    assert smoke[0]['start']<smoke[0]['deadline']<=smoke[0]['end']<=smoke[1]['start']
    assert smoke[1]['status']==0 and not smoke[1]['timeout']
    assert smoke[1]['resumed']['one']==smoke[0]['saved']
    assert q['queue']=='M9-20261227T1439Z' and q['session']==q['pid']==1284 and q['inference']['pid']==781
    assert q['source']==sig(HERE/'queue9.py')
    assert utc(q['deadline'])==q['epoch']==END
    for key,delta in [('review',1200),('no_new_simulation',600),('stop_children',150),('checkpoint_by',120)]:
        assert utc(q[key])==END-delta
    assert all(pg[k]==v for k,v in q.items())
    assert pg['experiment']['completed']=={'normal':80,'disturb':80}
    assert pg['experiment']['quartets']=={'normal':20,'disturb':20}
    assert not pg['experiment']['interrupted'] and pg['cameras']['episodes']==160
    assert not pg['cameras']['errors'] and pg['cameras']['running']==pg['cameras']['waiting']==0
    assert obs['final']==(not preview)
    assert obs['progress_sha256']==sig(base/'progress.json')
    for name,h in obs['source'].items():assert sig(HERE/name)==h,name
    assert obs['snapshot']==sig(base/'revision/snapshot.json')
    jobs=read(d/'jobs.json')
    byname={j['id']:j for j in jobs}
    assert len(byname)==len(jobs)
    for lane in ['sim','cpu']:
        group=sorted([j for j in jobs if j['lane']==lane],key=lambda j:j['start'])
        for a,b in zip(group,group[1:]):assert a['end']<=b['start'],(a['id'],b['id'])
    for j in jobs:
        assert j['state']==pg['jobs'][j['id']]
        assert j['created']<=j['start']<END-(600 if j['lane']=='sim' else 150)
        if j['state']=='done':
            assert j['status']==0 and j['start']<j['end']<END-120
        if j['state']=='error':
            assert j['id'] in ('devcam','windows','hidden')
            assert j['end']<byname['run_formal']['start'] and byname[j['id']+'2']['state']=='done'
    for j in ['run_formal','render_measure','verify_delivery','branches_pilot','branches_all',
              'variant_dev','film_ab01','film_s92']:assert byname[j]['state']=='done',j
    assert byname['run_formal']['end']<=byname['verify_delivery']['start']<byname['branches_pilot']['start']
    assert byname['branches_all']['end']<=byname['variant_dev']['start']
    assert byname['variant_dev']['end']<=byname['variant_supp']['start']
    entries=json.loads(gzip.decompress((d/'logs.json.gz').read_bytes()))
    index=list(csv.DictReader(io.StringIO((d/'log_index.csv').read_bytes().decode())))
    assert set(entries)=={i['source'] for i in index} and len(index)==len(entries)
    for i in index:
        data=entries[i['source']].encode()
        assert len(data)==int(i['bytes']) and hashlib.sha256(data).hexdigest()==i['sha256']
    log=entries['m9-dev/queue9.log'].splitlines()
    checks=[utc(x.split(' ',1)[0]) for x in log if ' CHECK ' in x]
    assert checks and all(0<=y-x<=900 for x,y in zip([utc(q['start'])]+checks,checks+[utc(pg['now'])]))
    assert 'Timeout and resume verified' in log[0]
    for prefix in ['normal','disturb']:
        assert len([p for p in entries if p.startswith('logs/'+prefix+'/')])==80
    # Every new episode has one begin marker. Old baselines were only measured here.
    records={}
    for path in sorted((base/'revision/records').glob('*.json.gz')):
        for item in json.loads(gzip.decompress(path.read_bytes())):
            row=json.loads(item['source'])['row']
            if row['reused']:continue
            ex=json.loads(item['executed'])
            assert ex['start']<END-600 and ex['start']<=ex['end']<=utc(obs['checked'])+1
            key=(row['key'],row['mode'])
            assert key not in records
            records[key]=ex
            file='revision/logs/'+row['test']+'/'+row['key']+'_'+row['mode']+'.log'
            lines=entries[file].splitlines()
            assert sum(t.startswith('BEGIN ') for t in lines)==1
            assert sum(' MEASURED ' in t for t in lines)==1
    seq=sorted(records.values(),key=lambda x:x['start'])
    assert all(x['end']<=y['start'] for x,y in zip(seq,seq[1:]))
    if not preview:
        done=read(d/'ended.json')
        post=read(d/'post_progress.json')
        assert all(done[k]==v for k,v in q.items())
        assert not obs['active'] and not pg['running'] and not obs['socket_alive']
        assert pg['stopped']==done['stopped'] and utc(done['stopped'])<=utc(obs['checked'])<END-120
        assert log[-1].split()[1]=='EXIT' and 'TOTAL ' in entries['m9-dev/eye9.log']
        assert pg['jobs']['variant_supp']=='done' and all(x in ('done','error') for x in pg['jobs'].values())
        assert pg['post']==post and not post['issues'] and not post['running']
        assert all(snap[k]==post[k] for k in ('now','batches','debt','seal','state','capacity','deadline'))
        assert snap['verified_all_server_bytes'] and cmd['seal']==snap['seal']
        assert not any(post['debt']['supplement'][k] for k in ['incomplete','active','unmeasured'])
        assert all(not v for v in post['debt']['development'].values())
        assert pg['experiment']['count']==160 and pg['experiment']['eta_all']=='done'
        result=read(base/'revision/summary.json')
        for cohort in ('development','supplement'):
            for field in ['complete','pairs','by_mode','first_gain','first_loss','passed_gain','passed_loss']:
                assert result[cohort][field]==post[cohort][field]
        expected=[(f's92_{k:04d}',m) for k in range(snap['batches']*4+4) for m in ['stock','fit']]
        missing=[x for x in expected if x not in records]
        assert cmd['missing'][0]==list(missing[0])
        batch=int(missing[0][0][4:])//4
        assert cmd['batch']==batch+1 and cmd['missing']==[list(x) for x in missing if int(x[0][4:])//4==batch]
        stamp=read(base/'handoff_receipt.json') if (base/'handoff_receipt.json').exists() else None
        if stamp:
            assert stamp['final'] and utc(stamp['at'])<END-120
            for f,h in stamp['sha256'].items():assert sig(base/f)==h,f
    sums=(d/'SHA256SUMS').read_text(encoding='utf8').splitlines()
    paths=set()
    for line in sums:
        h,k=line.split('  ',1)
        assert k not in paths and Path(k).name==k and sig(d/k)==h,k
        paths.add(k)
    assert paths=={p.name for p in d.iterdir() if p.is_file() and p.name!='SHA256SUMS'}
    print('Queue and logs verified',len(jobs),'jobs',len(index),'logs',len(checks),'checks',
          'preview' if preview else 'closed')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('--preview',action='store_true')
    a=p.parse_args()
    verify(a.root,a.preview)
