"""Historical TGS consolidation, adapted to the frozen CCG episode scorer."""
import numpy as np
from ccg.core.levels import from_board
from ccg.curation.learning_bands import Bands

ALLOCATION=Bands(0,.85,.15)
REPLAY_SLOTS=ALLOCATION.counts(256)[2]
FRESH_SLOTS=256-REPLAY_SLOTS

def curate(rows,wins,memory,evaluate,rng):
    k=np.asarray(wins,dtype=np.int32)
    assert len(rows)==2000 and k.shape==(2000,) and np.all((k>=0)&(k<=10))
    p=k/10
    top=np.argsort(-k*(10-k),kind='stable')[:FRESH_SLOTS]
    replay,rates,info=memory.select(REPLAY_SLOTS,evaluate,rng,'CURRENT_L')
    short=REPLAY_SLOTS-len(replay)
    fallback=np.argsort(np.abs(k-7),kind='stable')[:short]
    indices=np.concatenate((top,fallback))
    # Store only eligible fresh candidates, at most 256 nearest to p=.8.
    memory.admit([from_board(r) for r in rows],p,max_admit=256)
    info.update(replay_ranking='CURRENT_L',fresh_learning_count=FRESH_SLOTS,consolidation_count=REPLAY_SLOTS,
                replay_fallback=short,buffer_size=len(memory.rows))
    assert len(indices)+len(replay)==256
    return indices,replay,np.concatenate((p[indices],rates)),info
