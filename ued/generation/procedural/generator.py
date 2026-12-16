"""Fixed structural generator with deterministic parallel proposal scheduling."""
from collections import Counter
import concurrent.futures as cf
import multiprocessing as mp
from .targets import actions
from .generators import make,eligible
from .metrics import matches

def proposal(job):
    action,family,seed=job
    for attempt in range(2048):
        try:row=make(family,action,seed+attempt)
        except ValueError:continue
        if matches(row,action):
            return dict(row,action_id=action['id'],generator_family=family,proposal_attempts=attempt+1)
    raise RuntimeError(f"Exhausted target {action['id']} / {family}")

class Generator:
    def __init__(self,seed,workers=4):
        if not 1<=workers<=16:raise ValueError('workers must be 1..16')
        self.seed=int(seed);self.actions=actions();self.workers=workers
        self.executor=None;self.cursor=0;self.counts=Counter()
    def __enter__(self):
        if self.workers>1:self.executor=cf.ProcessPoolExecutor(self.workers,mp_context=mp.get_context('spawn'))
        return self
    def __exit__(self,*args):
        if self.executor:self.executor.shutdown();self.executor=None
    def generate(self,ids,seen,families=None):
        ids=list(map(int,ids));pending=list(range(len(ids)));rows=[None]*len(ids)
        if any(not 0<=i<48 for i in ids):raise ValueError('Invalid target')
        if families is None:
            families=[]
            for i in ids:
                fs=eligible(self.actions[i]);families.append(fs[self.counts[i]%len(fs)]);self.counts[i]+=1
        else:
            families=list(families)
            if len(families)!=len(ids) or any(f not in eligible(self.actions[i]) for i,f in zip(ids,families)):raise ValueError('Invalid family')
        attempts=0;start=self.cursor
        while pending:
            retry=[]
            for offset in range(0,len(pending),2000):
                slots=pending[offset:offset+2000];jobs=[]
                for slot in slots:
                    jobs.append((self.actions[ids[slot]],families[slot],self.seed*10**13+self.cursor*2048))
                    self.cursor+=1
                results=self.executor.map(proposal,jobs,chunksize=2) if self.executor else map(proposal,jobs)
                for slot,row in zip(slots,results,strict=True):
                    attempts+=row['proposal_attempts']
                    if row['topology_sha256'] in seen:retry.append(slot);continue
                    seen.add(row['topology_sha256']);rows[slot]=row
            pending=retry
            if self.cursor-start>max(10000,len(ids)*100):raise RuntimeError('Topology supply exhausted')
        return rows,dict(proposals=attempts,unique=len(rows),candidate_slots=self.cursor-start)
