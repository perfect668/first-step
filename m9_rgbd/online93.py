"""Single isolated execution and M5 scoring. Only this side holds the state and seed."""
import os,time,argparse,multiprocessing as mp
from pathlib import Path
import numpy as np
from body9 import Body as PhysicalBody
from common9 import Z,read,dump,sha,STAGES
from queue9 import lock,atomic
from trial9 import finish
from fuse93 import SETTINGS
from rig93 import Live,CHANNELS,SCHEMA
from clips93 import write_images

class Body(PhysicalBody):
    def __init__(self,out,record,group,full_images):
        super().__init__(out,record,True,False)
        self.mode=SETTINGS['group'][group][0]
        self.full_images=full_images
        (out/'images').mkdir()

    def observe(self):
        tick=self.env.tick
        assert not self.observed or tick>self.observed[-1]
        self.observed.append(tick)
        if self.cam is None:
            self.cam=Live(self.out,self.last.j,self.last.gap,self.mode)
            dump(self.out/'camera.json',dict(schema=SCHEMA,version=self.cam.cfg['version'],
                native={k:self.cam.r.cal[k+'_K'] for k in CHANNELS},depth_unit=.001,invalid=0,mode=self.mode))
        item=self.cam.expose(tick,self.q,self.last.j,self.last.gap)
        row=self.cam.samples[-1]
        start=time.perf_counter()
        stage=getattr(self,'phase','S0')
        # The first network frame follows clear_rim / free_fold. Store the
        # scan, approach, close, trial and handoff frames without lossy RGB.
        if self.full_images or stage not in STAGES:
            f=self.out/'images'/f'{tick}.zst'
            write_images(f,self.cam.last_images)
            row.update(archive=sha(f),bytes=f.stat().st_size)
        row.update(phase=stage,archive_ms=(time.perf_counter()-start)*1e3)
        return item

def execution(out,record,group,full_images=False):
    from controller93 import drive
    ctx=mp.get_context('spawn')
    np.random.seed(record['seed'])
    start=time.perf_counter()
    body=Body(out,record,group,full_images)
    setup=time.perf_counter()-start
    parent,child=ctx.Pipe(duplex=True)
    proc=ctx.Process(target=drive,args=(child,group))
    proc.start()
    child.close()
    try:
        body.serve(parent)
        parent.send(str(out))
    finally:
        parent.close()
        proc.join(60)
        if proc.is_alive():
            proc.terminate()
            proc.join()
    if proc.exitcode!=0:raise RuntimeError(('Control process',proc.exitcode))
    wall=time.perf_counter()-start
    body.save()
    dump(out/'condition.json',dict(scene=record,group=group,disturb=False,refine=False,
        started_empty=True,reset_s=setup,execution_s=wall-setup,total_unscored_s=wall,
        physical_tick=body.env.tick,initial_stable=body.env.passed,full_images=full_images))
    print('EXECUTED',record['id'],group,body.env.tick,round(wall,2),flush=True)

def run(out,record,group,seal=None,full_images=False):
    assert group in SETTINGS['group']
    done=out/'complete.json'
    with lock(out.parent/(group+'.lock')):
        if done.exists():
            prior=read(done)
            assert prior['seal']==seal
            return prior
        if not (out/'executed.json').exists():
            assert not out.exists(),out
            start=time.time()
            execution(out,record,group,full_images)
            atomic(out/'executed.json',dict(start=start,end=time.time(),seal=seal,wall_s=time.time()-start))
        else:assert read(out/'executed.json')['seal']==seal
        return finish(out)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('key')
    p.add_argument('groups',nargs='+',choices=SETTINGS['group'])
    p.add_argument('--full',action='store_true')
    args=p.parse_args()
    from common7 import spec
    assert args.tag.isalnum() and args.key in ('tr00','tr01','tr02','va00','va01','va02','va03')
    rec=spec(args.key)
    assert not (Z/'freeze.json').exists()
    with lock(Z/'sim.lock'):
        for group in args.groups:
            run(Z/'dev'/args.tag/args.key/group,rec,group,full_images=args.full)
if __name__=='__main__':main()
