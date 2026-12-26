"""Run one paired-condition member. M5 owns reset, contacts, capture, retreat and settling."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
from assess import save
from episode import Episode
from offset import rejected
import policy
from paths import ExecutionArm, ACTIVE, advance, release_stream, reset_arm
from worlds import now


class Trial(Episode):
    def __init__(self,out,shift,mode):
        super().__init__(out,shift)
        self.mode = mode
        self.timing = []
        self.controller = None
        self.cursor = 0
        self.last_was_original = True
        if mode!='A':
            self.kin = ExecutionArm(self.cfg)
            np.testing.assert_array_equal(self.kin.at.j,self.last.j)
            np.testing.assert_array_equal(self.kin.at.tip,self.last.tip)
            self.last = self.kin.at

    def measured(self,phase,commands):
        # Boundary just before the next M5 command, excluding physics execution.
        stream = iter(commands)
        while True:
            a = now()
            try:
                cmd = next(stream)
            except StopIteration:
                break
            ms = (now()-a)*1.e3
            self.timing.append(dict(phase=phase,tick=self.env.tick,total_ms=ms,
                 path_ms=0.,kin_ms=ms,sync_ms=0.,sim_ms=0.,score_ms=0.,other_ms=0.,feedback_ms=0.))
            yield cmd

    def corrected(self,phase):
        k = self.kin
        path = k.path
        if phase in ('to_knee','spread'):
            self.cursor = 0
        for _ in range(path.n[phase]):
            idx = self.cursor
            step = path.steps[idx]
            assert phase==step.phase and len(self.grip.ids)>0 and self.last is k.at
            if self.controller is None:
                cmd = advance(k,self.last,step,np.zeros(3))
            else:
                cmd,timing = self.controller.decide(self,path,idx,k.build_ms)
                self.timing.append(timing)
            k.build_ms = 0.
            k.step(cmd)
            self.cursor += 1
            self.last_was_original = np.array_equal(cmd.j,step.current.j)
            yield cmd

    def play(self,phase,commands,close=False,release=False,until=None):
        if phase in ACTIVE:
            assert not close and not release
            if self.mode=='A':
                commands = self.measured(phase,commands)
            else:
                if phase=='spread':
                    self.kin.prepare_cover()
                commands = self.corrected(phase)
            if until is not None and self.mode!='zero':
                original = until
                def until(state):
                    t = now()
                    value = original(state)
                    dt = (now()-t)*1000
                    self.timing[-1]['feedback_ms'] = dt
                    self.timing[-1]['total_ms'] += dt
                    return value
        elif phase=='let_go' and self.mode!='A' and not self.last_was_original:
            commands = release_stream(self.kin,self.last,True)
        super().play(phase,commands,close,release,until)

    def dump(self):
        super().dump()
        save(self.out/'timing.json',self.timing)
        if self.controller is not None:
            self.controller.finish(self.out)


def run(out,shift,mode,params,seed,make=None):
    assert shift in (0,-20,20,-10,10)
    print('begin',out,shift,mode,seed,flush=True)
    try:
        s = Trial(out,shift,mode)
    except RuntimeError as error:
        rejected(error,out,shift)
        save(out/'timing.json',[])
        return
    if mode=='B':
        if make is None:
            from planner6 import Planner
            make = Planner
        s.controller = make(s,params,seed)
    try:
        policy.full(s)
    except ValueError as error:
        s.note('stopped',reason=str(error))
        print('stopped',error,flush=True)
    finally:
        s.dump()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('mode',choices=('A','B','zero'))
    p.add_argument('shift',type=int)
    p.add_argument('--params',type=Path,default=Path(__file__).with_name('m6.json'))
    p.add_argument('--seed',type=int,default=20261226)
    args = p.parse_args()
    params = json.loads(args.params.read_text()) if args.params.exists() else {}
    run(args.out,args.shift,args.mode,params,args.seed)
    save(args.out/'condition.json',dict(mode=args.mode,shift=args.shift,params=params,seed=args.seed))
    from checks import check
    check(args.out,Path(os.environ['M5_LIB']))


if __name__=='__main__':
    main()
