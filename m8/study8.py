"""Round boundaries, truthful denominators and hierarchical summaries."""
from common8 import *
from common7 import STAGES,REMOVE,RETURN,PROTECT
from features7 import IDS

METHODS=('mean','shuffle','rgb')
PERIODS=('approach','uncover','settle1','regrasp','cover','settle2')
ZONES=('right_calf',*PROTECT)
SENSOR=('visible','self_hidden','robot_hidden','scene_hidden','out_of_view','boundary')

def folder(pool):
    if pool=='comparison' and not (A/'freeze.json').exists():
        raise RuntimeError('Comparison is locked until selection is frozen')
    if pool not in ['demo','validation','comparison','train']:raise ValueError(pool)
    return R/pool

def episodes(pool):
    folder(pool)
    result=[r for r in read(R/'episodes.json') if
            (r['episode']=='teacher/tr00' if pool=='demo' else r['pool']==pool)]
    assert result and all(x['start']+x['n']==y['start'] for x,y in zip(result,result[1:]))
    return result

def which(r):
    return dict(idx=int(r['idx']),scene=r['scene'],episode=r['episode'],group=r['group'],passed=int(r['passed']))

def fingerprint(r,mode):
    return dict(**which(r),method=mode)

def truth_view(rr):
    first=rr[0]['start']
    count=sum(r['n'] for r in rr)
    return np.load(R/'truth.npy','r')[first:first+count]

def bounds_in(r,start):
    return slice(r['start']-start,r['start']-start+r['n'])

def stats(x,scale=1.):
    a=np.asarray(x).reshape(-1)
    if not a.size:return dict(n=0,mean=None,median=None,p95=None,max=None)
    assert np.isfinite(a).all()
    med,p95=np.quantile(a,[.5,.95])
    return dict(n=len(a),mean=float(np.mean(a,dtype='f8')*scale),median=float(med*scale),
                p95=float(p95*scale),max=float(np.max(a)*scale))

def nested(records,keys,metrics,totals=('n',),both=True):
    """Each input row is already an episode statistic on one slice.
    Empty slices count toward attempts, not towards the mean."""
    groups=defaultdict(list)
    for r in records:
        for g in (['all',r['group']] if both else ['all']):
            groups[(g,*(r[k] for k in keys))].append(r)
    out=[]
    for name,rr in groups.items():
        row=dict(zip(('group',*keys),name))
        rids=[r['idx'] for r in rr]
        assert len(set(rids))==len(rids),name
        scenes=sorted({r['scene'] for r in rr})
        good=[r for r in rr if r.get('n',1)>0]
        row.update(attempted=len(rr),episodes=len(good),all_scenes=len(scenes),
                   scenes=len(set(r['scene'] for r in good)))
        for field in totals:row[field]=sum(r[field] for r in rr)
        for field in metrics:
            subset=defaultdict(list)
            for r in good:
                v=r.get(field)
                if v is not None and np.isfinite(v):subset[r['scene']].append(v)
            row[field]=float(np.mean([np.mean(x) for x in subset.values()])) if subset else None
        if good and 'mean' in metrics:
            worst=max(good,key=lambda r:r['mean'])
            row.update(worst_episode=worst['episode'],worst_mean=worst['mean'])
        if good and 'max' in good[0]:
            row['max']=float(max(x['max'] for x in good))
        out.append(row)
    return out

def neighborhoods(r):
    # Diagnostic material neighborhoods. Never input to the reconstructor.
    out=[]
    rest=load(A/'mesh.npz')['rest'].astype('f8')
    path=O/r['episode']
    result=read(path/'result.json')
    closed=result['closed']
    ticks=[int(ev['tick']) for ev in read(path/'events.json') if ev['event']=='close']
    assert len(ticks)==len(closed)<=2
    for k in range(2):
        ids=closed[k] if k<len(closed) else []
        tick=ticks[k] if k<len(ticks) else None
        status='not_reached' if tick is None else 'miss' if not ids else 'bound'
        near=np.zeros(1891,bool)
        if ids:
            centre=rest[ids].mean(0)
            near=np.linalg.norm(rest-centre,axis=1)<=.0600001
            assert near[ids].all()
        out.append(dict(grasp=k+1,status=status,ids=ids,tick=tick,near=near))
    return out

def shuffle_index(rr,data):
    """Half-cycle permutation by exact phase, no self-episode donors.
    In a dominated stratum, only targets without a valid rotated donor
    draw a replacement within the same phase. A single-episode phase
    falls back to another episode in its period, marked in the index."""
    off=rr[0]['start']
    end=rr[-1]['start']+rr[-1]['n']
    ix=np.arange(off,end)
    phase=data['phase'][ix]
    period=data['period'][ix]
    ei=data['ei'][ix]
    scene=np.array([r['scene'] for r in rr])[ei-rr[0]['idx']]
    rng=np.random.default_rng(SEED+839)
    mapping=np.full(len(ix),-1,np.int64)
    kind=np.full(len(ix),'rotated',dtype='<U18')
    for p in sorted(set(phase)):
        w=np.flatnonzero(phase==p)
        order=w[np.lexsort((rng.random(len(w)),ei[w],scene[w]))]
        donor=np.roll(order,len(order)//2)
        mapping[order]=donor
        # Prefer another initial condition, even on a rare phase.
        for s in sorted(set(scene[w])):
            own=w[scene[w]==s]
            bad=own[scene[mapping[own]]==s]
            if not len(bad):continue
            foreign=w[scene[w]!=s]
            if len(foreign):
                mapping[bad]=rng.choice(foreign,len(bad),replace=True)
                kind[bad]='phase_reuse'
            else:
                for e in sorted(set(ei[bad])):
                    target=bad[ei[bad]==e]
                    other=w[ei[w]!=e]
                    if len(other):
                        mapping[target]=rng.choice(other,len(target),replace=True)
                        kind[target]='same_scene'
                    else:
                        other=np.flatnonzero((period==period[w[0]])&(ei!=e))
                        assert len(other)>0
                        mapping[target]=rng.choice(other,len(target),replace=True)
                        kind[target]='period_only'
    assert (mapping>=0).all() and (ei!=ei[mapping]).all()
    assert (period[mapping]==period).all()
    return mapping,kind

class Study:
    def __init__(self,pool,dest=None,with_predictions=True):
        self.pool=pool
        self.rr=episodes(pool)
        self.offset=self.rr[0]['start']
        self.p=folder(pool) if dest is None else Path(dest)
        self.p.mkdir(exist_ok=True,parents=True)
        self.data=load(R/'dataset.npz')
        self.q=truth_view(self.rr)
        self.n=len(self.q)
        self.methods=METHODS if pool!='demo' else ('mean','rgb')
        self.template=np.load(A/'mean_bed.npy')
        if with_predictions:
            self.pred=np.load(self.p/'prediction.npy','r')
            assert self.pred.shape==self.q.shape
            if pool!='demo':
                self.donor,self.kind=shuffle_index(self.rr,self.data)
                self.shuffled=np.load(self.p/'shuffled_prediction.npy','r')
                assert self.shuffled.shape==self.pred.shape
                receipt=read(self.p/'shuffle.json')
                assert sha(self.p/'shuffled_prediction.npy')==receipt['sha256']
                assert sha(self.p/'prediction.npy')==receipt['ordered_sha256']
                probe=load(self.p/'donors.npz')
                np.testing.assert_array_equal(probe['row'],np.arange(self.n)+self.offset)
                np.testing.assert_array_equal(probe['donor'],self.donor+self.offset)
                np.testing.assert_array_equal(probe['kind'],self.kind)
    def ix(self,r):
        return bounds_in(r,self.offset)
    def estimates(self,r):
        sl=self.ix(r)
        yield 'truth',self.q[sl]
        yield 'mean',np.broadcast_to(self.template,(r['n'],1891,3))
        if self.pool!='demo':yield 'shuffle',self.shuffled[sl]
        yield 'rgb',self.pred[sl]
