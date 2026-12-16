"""Unified entry point for SFL, Learning Bands, G12, Two Stage and Uniform."""
import argparse,gzip,hashlib,json,math,os,time
from pathlib import Path
import numpy as np

METHODS=('sfl','learning_bands','g12','two_stage','uniform')
UNIT=65536
def atomic(path,data):
    tmp=path.with_name(path.name+'.tmp');tmp.write_bytes(data);os.replace(tmp,path)
def write(path,obj):
    atomic(path,json.dumps(obj,allow_nan=False,indent=2).encode())
def append(path,obj):
    with path.open('a') as f:f.write(json.dumps(obj,allow_nan=False)+'\n');f.flush()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=METHODS,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--updates',type=int,default=4577)
    p.add_argument('--bands',type=float,nargs=3,metavar=('LIMIT','LEARNING','CONSOLIDATION'))
    p.add_argument('--limit-target',type=float);p.add_argument('--replay-ranking',choices=('F_MAX','DELTA_L','CURRENT_L'))
    p.add_argument('--generator-workers',type=int,default=4);p.add_argument('--heldout',type=Path)
    p.add_argument('--actor-batch',type=int,default=2560)
    a=p.parse_args()
    if not 0<=a.seed<2**32 or not 1<=a.updates<=4577:raise ValueError("Invalid seed or updates")
    if a.method!='learning_bands' and any(v is not None for v in (a.bands,a.limit_target,a.replay_ranking)):raise ValueError("Bands options apply only to Learning Bands")
    if a.output.exists():raise FileExistsError(a.output)
    from ued.core.determinism import configure
    configure()
    import jax
    import jax.numpy as jnp
    from flax import serialization
    from ued.core.ppo import setup
    from ued.core.rollouts import SFLScorer,EpisodeScorer
    from ued.core.levels import pack,from_board,topology
    from ued.core.checkpoints import save_params
    from ued.curation.learning_bands import Bands,Replay,select as select_bands
    from ued.curation.sfl import select as select_sfl
    from ued.generation.g12 import mutate
    from ued.generation.procedural.generator import Generator
    from ued.tgs.teacher import Teacher,refresh
    from ued.evaluation.datasets import load
    is_tgs=a.method in ('two_stage','uniform')
    freq=10 if is_tgs else 100;entropy=.005 if is_tgs else 0.
    bands=Bands(*(a.bands or [.15,.70,.15]),limit_target=.3 if a.limit_target is None else a.limit_target,replay_ranking=a.replay_ranking or 'F_MAX')
    out=a.output;out.mkdir(parents=True)
    for d in ('checkpoints','metrics','audits'): (out/d).mkdir()
    dataset=load(a.heldout) if a.heldout else None
    seen={topology(r) for r in dataset[0]} if dataset else set()
    state,block=setup(a.seed,a.updates,entropy)
    scorer=SFLScorer() if not is_tgs else None;episode=EpisodeScorer(a.actor_batch)
    train_key=jax.random.PRNGKey(a.seed);pool_key=jax.random.PRNGKey(a.seed)
    train_key=jax.random.fold_in(train_key,100);pool_key=jax.random.fold_in(pool_key,200)
    replay_rng=np.random.default_rng(a.seed);memory=Replay()
    teacher=Teacher(a.method,760074+a.seed) if is_tgs else None
    milestones={0:0,a.updates:math.ceil(a.updates*UNIT/50000000)*50000000}
    for target in range(50000000,a.updates*UNIT,50000000):
        u=(target+UNIT-1)//UNIT
        if u<a.updates:milestones[u]=target
    budgets=dict(ppo_steps=0,pool_steps=0,screen_steps=0,replay_steps=0,confirmation_steps=0,evaluation_steps=0)
    manifest=dict(method=a.method,seed=a.seed,updates=a.updates,refresh=freq,entropy=entropy,device=str(jax.devices()),
                  actor_batch=a.actor_batch,bands=bands.__dict__ if a.method=='learning_bands' else None,
                  dataset=dataset[2] if dataset else None,
                  source_hashes={str(f.relative_to(Path(__file__).parent)):hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.rglob('*.py')})
    write(out/'manifest.json',manifest)
    def checkpoint(u):
        label=f'u{u:05d}'
        tmp=out/'checkpoints'/f'{label}.tmp';dest=out/'checkpoints'/f'{label}.safetensors'
        save_params(state.params,str(tmp));os.replace(tmp,dest)
        result=dict(update=u,ppo_steps=u*UNIT,checkpoint=dest.name,target_steps=milestones.get(u),budget=dict(budgets))
        if dataset and u in milestones:
            req=[(r,i,10) for i,r in enumerate(dataset[0])]
            wins,steps=episode.score(state.params,req,94094,94001,u)
            budgets['evaluation_steps']+=steps;result.update(success=float(np.mean(wins)/10),evaluation_steps=steps)
        write(out/'metrics'/f'{label}.json',result)
    checkpoint(0)
    started=time.monotonic();u=0
    # Generator is instantiated only for TGS; persistent CPU workers are shared across refreshes.
    from contextlib import nullcontext
    with (Generator(780100+a.seed,a.generator_workers) if is_tgs else nullcontext()) as generator:
        cycle=0
        while u<a.updates:
            began=time.monotonic();pool_key,key=jax.random.split(pool_key)
            if is_tgs:
                def screen(rows,offset):
                    req=[(from_board(r),offset+i,10) for i,r in enumerate(rows)]
                    return episode.score(state.params,req,a.seed,30,cycle)
                selected,info=refresh(teacher,generator,seen,screen)
                selected=[from_board(r) for r in selected];budgets['screen_steps']+=info['screen_steps']
            else:
                rows,p,steps=scorer.fresh(state.params,key);budgets['pool_steps']+=steps
                if a.method=='learning_bands':
                    def replay(rows,chunk):
                        return scorer.replay(state.params,jax.random.fold_in(key,100+chunk),rows)
                    selected,info=select_bands(rows,p,bands,memory,replay,replay_rng);budgets['replay_steps']+=info['replay_steps']
                else:
                    selected,rates,_=select_sfl(rows,p)
                    info=dict(mean_L=float(np.mean(rates*(1-rates))),pool_frontier=int(((p>=.4)&(p<=.6)).sum()))
                    if a.method=='g12':
                        screen=lambda req:episode.score(state.params,req,a.seed,81004,cycle)
                        confirm=lambda req:episode.score(state.params,req,a.seed,81006,cycle)
                        selected,edit,audit=mutate(selected,rates,a.seed,cycle,screen,confirm)
                        budgets['screen_steps']+=edit['screen_steps'];budgets['confirmation_steps']+=edit['confirmation_steps']
                        info['edits']=edit
                        atomic(out/'audits'/f'g12_{cycle:04d}.json.gz',gzip.compress(json.dumps(audit,separators=(',',':'),allow_nan=False).encode(),compresslevel=3,mtime=0))
            append(out/'metrics'/'curriculum.jsonl',dict(cycle=cycle,update=u,budget=dict(budgets),**info))
            levels=pack(selected);end=min(u+freq,a.updates)
            for boundary in sorted(v for v in milestones if u<v<end)+[end]:
                length=boundary-u
                (state,train_key),metrics=block(state,train_key,levels,length=length,tgs=is_tgs)
                data=jax.device_get(metrics)
                if not all(np.isfinite(v).all() for v in data.values()):raise RuntimeError('Nonfinite PPO metrics')
                for i in range(length):append(out/'metrics'/'training.jsonl',dict(update=u+i+1,**{k:float(v[i]) for k,v in data.items()}))
                u=boundary;budgets['ppo_steps']=u*UNIT
                checkpoint(u)
            # Full state is local-only; resumability is a separate validation task.
            atomic(out/'checkpoints'/'latest.msgpack',serialization.to_bytes(state))
            append(out/'metrics'/'progress.jsonl',dict(cycle=cycle,update=u,seconds=time.monotonic()-began,budget=dict(budgets)))
            print(json.dumps(dict(cycle=cycle,update=u,elapsed=time.monotonic()-started,budget=budgets)),flush=True);cycle+=1
    write(out/'exit.json',dict(status='COMPLETED',seconds=time.monotonic()-started,budget=budgets))
if __name__=='__main__':main()
