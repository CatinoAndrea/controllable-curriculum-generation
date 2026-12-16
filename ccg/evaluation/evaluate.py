"""Unified held-out evaluation and independently scored lower-tail estimates."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from .metrics import evaluate,DEFAULT_TAILS
from .datasets import load

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--model',action='append',required=True,metavar='METHOD_OR_LABEL=CHECKPOINT')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--rank-seed',type=int,default=94094);p.add_argument('--score-seed',type=int,default=94095)
    p.add_argument('--episodes',type=int,default=10);p.add_argument('--tail-fraction',type=float,action='append')
    p.add_argument('--actor-batch',type=int,default=2560);a=p.parse_args()
    if a.rank_seed==a.score_seed or not 1<=a.episodes<=a.actor_batch:raise ValueError("Use independent evaluation seeds and a valid episode count")
    fractions=a.tail_fraction or DEFAULT_TAILS
    if any(not 0<x<=1 for x in fractions):raise ValueError("Invalid tail fraction")
    rows,ids,dataset=load(a.dataset)
    from ccg.core.determinism import configure
    configure()
    from ccg.core.rollouts import EpisodeScorer
    from ccg.core.checkpoints import load_params
    scorer=EpisodeScorer(a.actor_batch)
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    summary={}
    for entry in a.model:
        label,path=entry.split('=',1)
        if not label or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in label) or label in summary:raise ValueError("Invalid or duplicate label")
        params=load_params(path)
        metrics,rank,score,steps=evaluate(scorer,params,rows,a.rank_seed,a.score_seed,a.episodes,fractions)
        summary[label]=dict(checkpoint_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                             **metrics,episodes_per_pass=len(rows)*a.episodes,executed_steps=steps)
        np.savez_compressed(a.output/(label+'.npz'),rank=rank,score=score,action_id=ids)
        print(label,json.dumps(summary[label]),flush=True)
    (a.output/'metrics.json').write_text(json.dumps(dict(dataset=dataset,rank_seed=a.rank_seed,score_seed=a.score_seed,episodes=a.episodes,models=summary,protocol='independent first-terminal episodes, lower-tail ranking on pass 1 and scoring on pass 2'),indent=2)+'\n')
if __name__=='__main__':main()
