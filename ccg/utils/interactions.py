"""Requested actor transitions, executed (including padding), and measured durations."""
from contextlib import contextmanager
from time import perf_counter
PHASES=('ppo','pool','replay','mutation_screen','structural_screen','confirmation','evaluation','generation','curation')

class Tracker:
    def __init__(self,state=None):
        self.data=state if state is not None else {p:dict(requested=0,executed=0,seconds=0.) for p in PHASES}
    @contextmanager
    def timer(self,phase):
        t=perf_counter()
        try:yield
        finally:self.data[phase]['seconds']+=perf_counter()-t
    def add(self,phase,requested,executed=None):
        requested=int(requested);executed=requested if executed is None else int(executed)
        if requested<0 or executed<requested:raise ValueError('Invalid interaction count')
        self.data[phase]['requested']+=requested;self.data[phase]['executed']+=executed
    def report(self):
        phases={p:dict(v) for p,v in self.data.items()}
        required=('ppo','pool','replay','mutation_screen','structural_screen','generation','curation')
        out=dict(phases=phases)
        for k in ('requested','executed'):
            out['training_'+k]=sum(phases[p][k] for p in required)
            out['total_'+k]=sum(v[k] for v in phases.values())
        out['ppo_steps']=phases['ppo']['requested']
        out['training_seconds']=sum(phases[p]['seconds'] for p in required)
        return out
