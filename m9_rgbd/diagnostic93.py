"""Compare the VB close and independent trial on the same snapshots.
Only post-hoc scoring below sees the execution-side label.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import argparse,time
import numpy as np
from common9 import Z,read,dump,sha,table,digest
from clipdata93 import Clip,catalog
from bench93 import selected,edge_pair,setup
from condition9 import condition
from cloth import Grip
from verify_grip93 import Trial,propose,accept
import verify_grip93,motion93,fuse93
from fuse93 import fuse,SETTINGS

def execute(c,chosen,passes):
    cfg,mesh=setup()
    priors=c.dense() if len(SETTINGS['probe']['anchor_steps'])>4 else c.prior()
    def frame(i):
        p=c.sample(i)
        tick=int(c.t[i])
        T=c.p['tip'][i]
        item=dict(tick=tick,packet=p,tip=T,locked=False)
        if i in priors:
            q,d,details=fuse(priors[i],p,'VB',passes=passes)
            used,info=condition(q,Grip.empty(T,c.p['gap'][i]),mesh)
            item.update(used=used,diag=d)
        if i>2:del c.cache[i]
        return item
    pre,closed=frame(1),frame(2)
    old,label=propose(closed['used'],closed['tip'],mesh)
    trial=Trial(pre,closed,old,chosen,mesh)
    for i in range(3,3+SETTINGS['probe']['commands']):trial.add(frame(i))
    result=trial.decision()
    new=accept(c.p['tip'][-1],result)
    assert new.ids.tolist()==result['ids']
    return dict(old=dict(method=label['method'],ids=old.ids.tolist(),local_m=old.local.tolist()),
                new=result,chosen=chosen,closed=digest(closed['used']),pre=digest(pre['used']),
                close_views=(closed['diag'][chosen,:4]>.07).any(0).tolist())

def exact(truth,pred):
    return bool(truth['ids']) and truth['ids']==pred['ids'] and truth['method']==pred['method']

def compare(truth,estimate):
    e=exact(truth,estimate)
    offset=None
    if e:
        a,b=[np.asarray(x['local_m'],'d') for x in (truth,estimate)]
        offset=float(np.linalg.norm(a-b,axis=1).max()*1e3)
    return e,offset

def item(job):
    split,r,dst,passes=job
    c=Clip(split,r)
    edge,_=selected(r)
    d=execute(c,edge_pair(edge,r['grasp']),passes)
    ev=read(Path(r['path'])/'events.json')
    truth=next(e for e in ev if e['event']=='close' and e['tick']==r['tick'])
    assert truth['ids']==r['actual'] and truth['method']==r['method']
    old,new=d['old'],d['new']
    omt,od=compare(truth,old)
    nmt,nd=compare(truth,new)
    dump(dst/(r['key']+'.json'),dict(prediction=d,truth=truth,record=r))
    return dict(pool=split,scene=r['scene'],key=r['key'],grasp=r['grasp'],tick=r['tick'],extension=int(r['extension']),
        actual=int(bool(truth['ids'])),actual_ids=truth['ids'],actual_method=truth['method'],
        old='held' if old['ids'] else 'empty',old_ids=old['ids'],old_method=old['method'],
        old_exact=int(omt),old_local_max_mm=od,motion=new['motion'],new=new['label'],new_ids=new['ids'],
        new_method=new['method'],new_exact=int(nmt),new_local_max_mm=nd,reason=new['reason'],
        candidates=len({tuple(x['ids']) for x in new['proposals'] if x['ids']}),
        support=new.get('lift_support'),offset_residual=new.get('offset_error_mm'),views=d['close_views'],
        top=new['motion_details']['top']['status'],head=new['motion_details']['head']['status'])

def confusion(rr,name):
    count=Counter((int(x['actual']),x[name]) for x in rr)
    yes=sum(int(x['actual']) for x in rr)
    no=len(rr)-yes
    p=dict(rule=name,n=len(rr),positives=yes,negatives=no,tp=count[1,'held'],tn=count[0,'empty'],
           fp=count[0,'held'],fn=count[1,'empty'],reject_positive=count[1,'reject']+count[1,'insufficient'],
           reject_negative=count[0,'reject']+count[0,'insufficient'])
    assert sum(p[k] for k in ['tp','tn','fp','fn','reject_negative','reject_positive'])==len(rr)
    if name!='motion':
        p.update(exact=sum(int(x[name+'_exact']) for x in rr))
    if name=='new':
        for tag,tr,prev,now in [('fixed_fp',0,'held','empty'),('rejected_fp',0,'held','reject'),
            ('fixed_fn',1,'empty','held'),('lost_tp',1,'held','empty'),('rejected_tp',1,'held','reject'),
            ('added_fp',0,'empty','held')]:
            p[tag]=sum(int(x['actual'])==tr and x['old']==prev and x['new']==now for x in rr)
    return p

def report(rr):
    data=[]
    for split in dict.fromkeys(x['pool'] for x in rr):
        for g in (1,2,0):
            bucket=[x for x in rr if x['pool']==split and (not g or int(x['grasp'])==g)]
            if bucket:
                for name in ('old','motion','new'):
                    data.append(dict(pool=split,grasp=g,**confusion(bucket,name)))
    return data

def main():
    p=argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('splits',nargs='+',choices=['train','validation','history'])
    p.add_argument('-j',type=int,default=4)
    p.add_argument('--ready',action='store_true')
    p.add_argument('--passes',type=int,choices=[1,2,3],default=SETTINGS['passes'])
    a=p.parse_args()
    if 'history' in a.splits:assert a.passes==SETTINGS['passes']
    dest=Z/'dev'/a.label
    assert not (dest/'diagnostic.csv').is_file()
    jobs=[]
    for split in a.splits:
        out=dest/split
        out.mkdir(exist_ok=True,parents=True)
        for r in catalog(split):
            if not (Z/'clips'/split/'raw'/r['key']/'q0.npz').exists():
                if a.ready:continue
                raise FileNotFoundError(r['path'])
            jobs.append((split,r,out,a.passes))
    start=time.monotonic()
    print('Clips',len(jobs),flush=True)
    with ProcessPoolExecutor(a.j) as pool:
        rr=[]
        for i,x in enumerate(pool.map(item,jobs)):
            rr.append(x)
            if (i+1)%10==0:print('done',i+1,round(time.monotonic()-start,2),flush=True)
    data=report(rr)
    table(dest/'diagnostic.csv',rr)
    table(dest/'matrix.csv',data)
    dump(dest/'run.json',dict(rules=dict(SETTINGS,passes=a.passes),programs={Path(t).name:sha(t) for t in [__file__,
        verify_grip93.__file__,motion93.__file__,fuse93.__file__,Z/'lib/surface93.so']},seconds=time.monotonic()-start))
    for row in data:
        if row['grasp']:print(*row.values())
    for g in (1,2):
        print(g,Counter(x['reason'] for x in rr if x['grasp']==g and x['actual']))
if __name__=='__main__':main()
