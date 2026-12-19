"""One Learning Bands implementation, with explicit overlap and replay semantics."""
from dataclasses import dataclass
import numpy as np
from ccg.core.utility import learnability

RANKINGS=("F_MAX","DELTA_L","CURRENT_L")

@dataclass(frozen=True)
class Bands:
    limit:float=.15
    learning:float=.70
    consolidation:float=.15
    limit_target:float=.3
    replay_ranking:str="F_MAX"
    def __post_init__(self):
        if any(x<0 or x>1 for x in (self.limit,self.learning,self.consolidation,self.limit_target)) or not np.isclose(self.limit+self.learning+self.consolidation,1,rtol=0,atol=1e-10):raise ValueError("Invalid allocation")
        if self.replay_ranking not in RANKINGS:raise ValueError("Invalid replay ranking")
    def counts(self,n):
        limit=int(n*self.limit+1e-9);replay=int(n*self.consolidation+1e-9)
        return limit,n-limit-replay,replay

def rank_replay(old,current,ids,method):
    old,current=np.asarray(old,dtype=np.float32),np.asarray(current,dtype=np.float32)
    ids=np.asarray(ids,dtype=np.int64)
    if old.shape!=current.shape or old.shape!=ids.shape or len(np.unique(ids))!=len(ids):raise ValueError("Invalid replay arrays")
    finite=np.isfinite(old)&np.isfinite(current)
    eligible=np.flatnonzero(finite&((old-current)>np.float32(.05)))
    a,b=old[eligible].astype(np.float64),current[eligible].astype(np.float64)
    if method=="F_MAX":score=a-b
    elif method=="DELTA_L":score=learnability(b)-learnability(a)
    elif method=="CURRENT_L":score=learnability(b)
    else:raise ValueError(method)
    return eligible[np.lexsort((ids[eligible],-score))]

class Replay:
    """Append-only memory of selected formerly competent fresh levels."""
    def __init__(self):self.rows=[];self.p=np.empty(0,np.float32)
    def admit(self,rows,p,max_admit=1000):
        p=np.asarray(p,dtype=np.float32)
        ids=np.flatnonzero(np.isfinite(p)&(p>=np.float32(.6))&(p<=np.float32(.95)))
        ids=ids[np.argsort(np.abs(p[ids]-.8),kind='stable')[:max_admit]]
        self.rows.extend(rows[int(i)] for i in ids);self.p=np.concatenate((self.p,p[ids]))
    def select(self,count,evaluate,rng,method):
        selected=[];scores=[];ids=[];evaluated=0;chunks=0;interaction_steps=0
        if not count:return selected,scores,dict(replay_evaluated=0,replay_steps=0,replay_real=0)
        order=rng.permutation(len(self.rows))
        for start in range(0,min(len(order),15000),5000):
            if len(ids)>=count:break
            take=order[start:start+5000]
            current,steps=evaluate([self.rows[int(i)] for i in take],chunks)
            current=np.asarray(current,dtype=np.float32);interaction_steps+=steps
            good=np.flatnonzero(np.isfinite(current)&((self.p[take]-current)>np.float32(.05)))
            ids.extend(take[good]);scores.extend(current[good]);evaluated+=len(take);chunks+=1
        forgetting=None
        if ids:
            ids=np.asarray(ids);scores=np.asarray(scores)
            rank=rank_replay(self.p[ids],scores,ids,method)[:count]
            selected=[self.rows[int(ids[i])] for i in rank]
            forgetting=float(np.mean(self.p[ids[rank]]-scores[rank])) if len(rank) else None
            scores=scores[rank].tolist()
        return selected,scores,dict(replay_evaluated=evaluated,replay_steps=interaction_steps,replay_real=len(selected),replay_mean_forgetting=forgetting)

def select(rows,p,bands,memory,evaluate_replay,rng,count=1000):
    p=np.asarray(p,dtype=np.float32)
    if len(rows)!=len(p) or len(rows)<count:raise ValueError("Insufficient pool")
    valid=np.isfinite(p)&(p>=0)&(p<=1)
    if valid.sum()<count:raise ValueError("Insufficient finite scores")
    nl,nn,nc=bands.counts(count)
    # Independent allocations intentionally permit overlap, as in the studied bands.
    limit=np.argsort(np.where(valid,np.abs(p-bands.limit_target),np.inf),kind="stable")[:nl]
    L=p*(1-p)
    learning=np.argsort(np.where(valid,-L,np.inf),kind="stable")[:nn]
    fallback=np.argsort(np.where(valid,np.abs(p-.7),np.inf),kind="stable")[:nc]
    replay,pr,info=memory.select(nc,evaluate_replay,rng,bands.replay_ranking)
    short=nc-len(replay)
    chosen=[rows[int(i)] for i in np.concatenate((limit,learning))]+replay+[rows[int(i)] for i in fallback[:short]]
    rates=np.concatenate((p[limit],p[learning],pr,p[fallback[:short]]))
    if nc:memory.admit(rows,p)
    assert len(chosen)==len(rates)==count
    return chosen,dict(info,limit_count=nl,learning_count=nn,consolidation_count=nc,replay_fallback=short,
                       mean_L=float(learnability(rates).mean()),frontier_fraction=float(np.mean((rates>=.4)&(rates<=.6))),pool_frontier=int(((p>=.4)&(p<=.6)).sum()),
                       buffer_size=len(memory.rows))
