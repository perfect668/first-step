"""Re-run the M5 S1 candidate and IK screen on a single frozen observation.

The original routine is interrupted at its rescan log. No motion is executed.
"""
import argparse
from types import SimpleNamespace as NS
from study8 import *
from motion import Kinematics,Command
from screen import Entry
from regrasp import cover, aim

class Scanned(Exception):
    pass

def stop(event,**info):
    if event!='rescan':raise RuntimeError(event)
    raise Scanned(info)

class Scan:
    def __init__(self):
        self.cfg=read(O/'teacher/tr00/config.json')
        self.k=Kinematics(self.cfg)
        self.guard=Entry(self.cfg,self.k)
        self.mesh=load(A/'mesh.npz')
    def select(self,q,st,i):
        j=st.data['j'][i]
        gap=st.data['gap'][i]
        self.k.at=self.k.fk(j.copy(),gap)
        np.testing.assert_allclose(self.k.at.tip,st.data['tip'][i],atol=1.e-7,rtol=0.)
        s=NS(q=q,env=NS(mesh=self.mesh),cfg=self.cfg,kin=self.k,guard=self.guard,note=stop)
        try:
            cover(s)
        except Scanned as done:return done.args[0]
        raise AssertionError('No rescan log')
    def close(self):self.guard.close()

def keys(o):
    return [(int(x['i']),float(x['angle'])) for x in o['candidates']]

def midpoint(x,i):
    return (x[i].astype('d')+x[i+1])*.5

def experiment(st,check_only):
    result=[]
    scan=Scan()
    for r in st.rr:
        path=O/r['episode']
        truth_states=read(path/'states.json')
        ref=next((e for e in read(path/'events.json') if e['event']=='rescan'),None)
        actual=read(path/'result.json')['closed']
        status='bound' if len(actual)==2 and actual[-1] else 'miss' if len(actual)==2 else 'no_close'
        estimates=[('truth',st.q[st.ix(r)])] if check_only else list(st.estimates(r))
        for kind,grid in estimates:
            row=dict(**fingerprint(r,kind),S1=int('S1' in truth_states),rescan=int(ref is not None),
                     actual=status,n=0,ref_found=0,pred_found=0,both=0,fp=0,fn=0,tn=0,same_edge=0,
                     true_candidate=0,blocked_on_truth=0)
            if not ref:
                result.append(row)
                continue
            t=ref['tick']
            assert t==truth_states['S1']['tick']
            i=(t-r['first'])//5
            assert st.data['tick'][r['start']+i]==t
            xyz=grid[i]
            gt=st.q[st.ix(r)][i]
            geom=scan.select(xyz,st,r['start']+i)
            a,b=ref['selected'],geom['selected']
            if kind=='truth':
                assert keys(geom)==keys(ref),(r['episode'],keys(geom),keys(ref))
                assert (a is None)==(b is None)
                if a is not None:
                    assert a['i']==b['i'] and a['angle']==b['angle']
                    np.testing.assert_allclose(a['p'],b['p'],rtol=0,atol=1.e-12)
            row.update(n=1,tick=t,ref_candidates=len(keys(ref)),candidates=len(keys(geom)),
                       ref_found=int(bool(a)),pred_found=int(bool(b)),both=int(bool(a and b)),
                       fp=int(bool(b and not a)),fn=int(bool(a and not b)),tn=int(not a and not b),
                       ref_edge=a and a['i'],edge=b and b['i'],same_edge=int(bool(a and b and a['i']==b['i'])))
            if b:
                edge=int(b['i'])
                where=midpoint(gt,edge)
                err=1000*(b['p']-where)
                target=aim(b)
                hit=scan.guard.test(target,target[:3,2],.010,gt,scan.mesh['faces'])
                row.update(location_mm=float(np.linalg.norm(err)),dx=err[0],dy=err[1],dz=err[2],
                           true_candidate=int(edge in [k for k,v in keys(ref)]),
                           blocked_on_truth=int(bool(hit)),angle=b['angle'],
                           predicted_x=b['p'][0],predicted_y=b['p'][1],predicted_z=b['p'][2],
                           true_x=where[0],true_y=where[1],true_z=where[2])
                if a:row['vs_selected_mm']=float(1000*np.linalg.norm(b['p']-np.array(a['p'])))
            result.append(row)
        print('scan',r['episode'],'S1' in truth_states,ref is not None,flush=True)
    scan.close()
    return result

def run(pool,dest=None,check_only=False):
    st=Study(pool,dest,not check_only)
    rows=experiment(st,check_only)
    totals=('n','S1','ref_found','pred_found','both','fp','fn','tn','same_edge','true_candidate','blocked_on_truth')
    out=nested(rows,['method'],['location_mm','vs_selected_mm'],totals)
    for r in out:
        assert r['n']==r['both']+r['fp']+r['fn']+r['tn']
        sel=[v for v in rows if v['method']==r['method'] and (r['group']=='all' or r['group']==v['group'])
            and v['pred_found']]
        r['located_scenes']=len({v['scene'] for v in sel})
        r['p95_if_found']=stats([v['location_mm'] for v in sel])['p95']
    table(st.p/('scan_reference.csv' if check_only else 'scan_episodes.csv'),rows)
    table(st.p/('scan_truth.csv' if check_only else 'scan.csv'),out)
    for v in out:
        if v['group']=='all':print(v,flush=True)
    print('SCAN_OK',pool,len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pool',choices=['demo','validation','comparison'])
    p.add_argument('--dir',type=Path)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    run(a.pool,a.dir,a.check)
