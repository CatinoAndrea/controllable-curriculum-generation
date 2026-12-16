"""One independent ranking/scoring protocol shared by evaluator and training."""
import numpy as np
from ccg.core.utility import lower_tail,empirical_cvar
DEFAULT_TAILS=(.001,.01,.05,.1)

def summarize(rank,score,fractions=DEFAULT_TAILS):
    rank=np.asarray(rank,dtype=float);score=np.asarray(score,dtype=float)
    tails={}
    for q in fractions:
        value,idx=lower_tail(rank,score,q)
        tails[str(q)]=dict(independent_lower_tail=value,empirical_cvar=empirical_cvar(score,q),levels=len(idx))
    return dict(mean_success=float(score.mean()),rank_mean=float(rank.mean()),lower_tail=tails)

def evaluate(scorer,params,rows,rank_seed,score_seed,episodes=10,fractions=DEFAULT_TAILS):
    if rank_seed==score_seed:raise ValueError('Independent seeds required')
    req=[(r,i,episodes) for i,r in enumerate(rows)]
    rank,rs=scorer.score(params,req,rank_seed,94000,0)
    score,ss=scorer.score(params,req,score_seed,94001,0)
    rank=np.asarray(rank)/episodes;score=np.asarray(score)/episodes
    return summarize(rank,score,fractions),rank,score,rs+ss
