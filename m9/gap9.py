from probe9 import *
from condition9 import prepare,crossings
lib,f,ij,d,boxes,starts,eq=prepare()
def fit(q,grip,pars,iters):
 p=np.array(q,'d',order='C',copy=True)
 locked=np.zeros(len(p),'i4')
 if len(grip.ids):
    locked[grip.ids]=1
    p[grip.ids]=grip.target()
 params=np.array(pars,'d')
 trace=np.zeros((iters,3),'i4')
 lib.fit9(len(f),len(ij),len(boxes),len(trace),*[x.ctypes.data for x in (f,ij,d,p,locked,boxes,starts,eq,params,trace)])
 return p.astype('f')
pool=Pool(nominal()[0],1)
for name in ['fold','spread','held','pull']:
 c,mesh,truth,q,obs,note=fixture(name)
 for x,y in [(.00205,.00205),(.0021,.003),(.0021,.0041),(.003,.0021),(.0041,.0021),(.0041,.0041)]:
    for lo,hi in [(.72,1.30),(.0,100)]:
        p=fit(q,obs.grip,[lo,hi,x,y],12)
        obs.q=p
        pool.start(obs,True)
        s=pool.run.launch(1).result()
        e=[s['error']]
        if not e[-1]:e.append(pool.run.launch(24).result()['error'])
        print(name,lo,x,y,round(np.linalg.norm(p-q,axis=1).mean()*1000,3),e,flush=True)
