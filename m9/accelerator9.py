"""Plan-only RPC on the single EnJade GPU process.

EnJade on this host refuses multiple CUDA-graph processes on one GPU. To
respect that lock the control process sends *its own* snapshot back to this
stateless interface. The launcher routes this separately from 'do'. No Body,
world, placement record, filesystem log or execution cache is an argument.
"""
from common9 import nominal
from planner9 import Receding

class PlanningService:
    def __init__(self):
        self.receding=None

    def request(self,kind,tick,*payload):
        if kind=='setup':
            assert self.receding is None
            initial,policy,seed,audit=payload
            cfg,mesh=nominal()
            self.receding=Receding(cfg,mesh,initial,policy,seed,audit)
            return None
        assert kind=='plan'
        obs,plan,index,x,u=payload
        assert obs.tick==tick
        timing={}
        try:
            delta=self.receding.decide(obs,plan,index,x,u,timing)
        except ValueError as err:
            return None,timing,str(err)
        return delta,timing,None

    def save(self,out):
        if self.receding is not None:self.receding.finish(out)
