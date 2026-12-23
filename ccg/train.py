"""Train SFL, Learning Bands, G12, Two Stage or Uniform; resume committed runs."""
import argparse,gzip,hashlib,io,json,os,time
from pathlib import Path
import numpy as np
from ccg.utils.storage import atomic,write,append,read,lock,rollback
from ccg.utils.checkpoints import UNIT,milestones,save_policy,commit,restore,decode_memory,tuple_tree
from ccg.utils.manifest import create,validate
from ccg.utils.interactions import Tracker
METHODS=('sfl','learning_bands','g12','two_stage','two_stage_consolidation','uniform')

def normalize(method,seed,updates=None,total_steps=None,checkpoint_interval=50000000,bands=None,
              limit_target=None,replay_ranking=None,generator_workers=4,heldout=None,actor_batch=2560):
    if method not in METHODS or type(seed)!=int or not 0<=seed<2**32:raise ValueError('Invalid method or seed')
    if updates is not None and total_steps is not None:raise ValueError('Choose updates or total_steps')
    requested=300000000 if updates is None and total_steps is None else int(total_steps if total_steps is not None else updates*UNIT)
    updates=requested//UNIT
    if updates<1 or checkpoint_interval<UNIT or not 1<=generator_workers<=16 or actor_batch<100:raise ValueError('Invalid training budget or runtime settings')
    if method=='two_stage_consolidation':
        if bands is not None or limit_target is not None or replay_ranking not in (None,'F_MAX','CURRENT_L'):
            raise ValueError('Two Stage consolidation supports F_MAX or CURRENT_L')
    elif method!='learning_bands' and any(v is not None for v in (bands,limit_target,replay_ranking)):
        raise ValueError('Replay settings require Learning Bands or Two Stage consolidation')
    from ccg.curation.learning_bands import Bands
    b=Bands(*(bands or [.15,.70,.15]),limit_target=.3 if limit_target is None else limit_target,replay_ranking=replay_ranking or 'F_MAX')
    is_tgs=method in ('two_stage','two_stage_consolidation','uniform')
    return dict(method=method,seed=seed,updates=updates,requested_steps=requested,checkpoint_interval=int(checkpoint_interval),
        bands=b.__dict__ if method=='learning_bands' else None,generator_workers=generator_workers,
        heldout=str(Path(heldout).resolve()) if heldout else None,actor_batch=actor_batch,refresh=10 if is_tgs else 100,
        entropy=.005 if is_tgs else 0.,ppo=dict(actors=256,rollout=256,epochs=4,minibatches=4,lr=.00025,gamma=.99,gae_lambda=.95,clip=.04,vf_coef=.5,max_grad_norm=.5),
        **({'consolidation_ranking': replay_ranking or 'CURRENT_L'} if method=='two_stage_consolidation' else {}),
        curriculum=dict(pool=2000 if is_tgs else 25000,selected=256 if is_tgs else 1000,exploration_per_target=5 if method in ('two_stage','two_stage_consolidation') else None,
                        random_actors=0 if is_tgs else 128,screen_episodes=10 if is_tgs or method=='g12' else None))

def run(config,out,resume=False,stop_after_refreshes=0):
    from ccg.core.determinism import configure
    configure()
    import jax
    import jax.numpy as jnp
    from flax import serialization
    from ccg.core.ppo import setup
    from ccg.core.rollouts import SFLScorer,EpisodeScorer
    from ccg.core.levels import pack,from_board,topology
    from ccg.curation.learning_bands import Bands,Replay,select as select_bands
    from ccg.curation.sfl import select as select_sfl
    from ccg.generation.g12 import mutate
    from ccg.generation.procedural.generator import Generator
    from ccg.tgs.teacher import Teacher,refresh
    from ccg.tgs.consolidation import curate
    from ccg.evaluation.datasets import load
    from ccg.core.levels import RESERVED_TOPOLOGIES
    from ccg.evaluation.metrics import evaluate
    from contextlib import nullcontext
    method=config['method'];seed=config['seed'];updates=config['updates'];freq=config['refresh']
    is_tgs=method in ('two_stage','two_stage_consolidation','uniform');bands=Bands(**config['bands']) if config['bands'] else None
    out=Path(out).resolve()
    if not resume:out.mkdir(parents=True,exist_ok=False)
    with lock(out/'run.lock'):
        if not resume:
            for d in ('checkpoints','metrics','audits'):(out/d).mkdir()
        dataset=load(config['heldout']) if config['heldout'] else None
        seen={topology(r) for r in dataset[0]} if dataset else set()
        if is_tgs:seen.update(RESERVED_TOPOLOGIES)
        manifest=create(config,dataset[2] if dataset else None,jax.devices())
        contract=hashlib.sha256(json.dumps({k:manifest[k] for k in ('schema','config','dataset','source_hashes','versions','determinism')},sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if resume:
            old=read(out/'manifest.json');validate(old,manifest)
            if (out/'exit.json').exists() and read(out/'exit.json').get('status')=='COMPLETED':
                print('Already completed:',out,flush=True);return
        else:write(out/'manifest.json',manifest)
        state,block=setup(seed,updates,config['entropy'])
        scorer=SFLScorer() if not is_tgs else None;episode=EpisodeScorer(config['actor_batch'])
        train_key=jax.random.fold_in(jax.random.PRNGKey(seed),100);pool_key=jax.random.fold_in(jax.random.PRNGKey(seed),200)
        replay_rng=np.random.default_rng(seed);memory=Replay();teacher=Teacher(method,760074+seed) if is_tgs else None
        marks=milestones(updates,config['checkpoint_interval'],config['requested_steps'])
        tracker=Tracker();u=cycle=0;elapsed=0.
        generator=Generator(780100+seed,config['generator_workers']) if is_tgs else None
        if resume:
            meta,solver,mem,seen=restore(out)
            if meta['contract']!=contract:raise ValueError('Snapshot source mismatch')
            u=meta['update'];cycle=meta['cycle'];elapsed=meta['elapsed']
            if not 0<=u<=updates or (u!=updates and u%freq):raise ValueError('Invalid resume boundary')
            state=serialization.from_bytes(state,solver)
            if int(state.step)!=u*16:raise ValueError('Optimizer step mismatch')
            train_key=jnp.asarray(meta['train_key'],jnp.uint32);pool_key=jnp.asarray(meta['pool_key'],jnp.uint32)
            replay_rng.bit_generator.state=meta['replay_rng'];decode_memory(mem,memory);tracker=Tracker(meta['tracker'])
            if teacher:
                teacher.rng.setstate(tuple_tree(meta['teacher_rng']));teacher.shuffle_rng.setstate(tuple_tree(meta['shuffle_rng']))
                generator.cursor=meta['generator_cursor'];generator.counts.update({int(k):v for k,v in meta['generator_counts'].items()})
            if tracker.report()['ppo_steps']!=u*UNIT:raise ValueError('Interaction count mismatch')
            rollback(out,meta)
            print('RESUMED',method,seed,u,flush=True)
        started=time.monotonic()
        def elapsed_now():return elapsed+time.monotonic()-started
        def snapshot():
            meta=dict(update=u,cycle=cycle,elapsed=elapsed_now(),train_key=np.asarray(train_key).tolist(),
                pool_key=np.asarray(pool_key).tolist(),replay_rng=replay_rng.bit_generator.state,tracker=tracker.data,
                contract=contract,teacher_rng=teacher.rng.getstate() if teacher else None,
                shuffle_rng=teacher.shuffle_rng.getstate() if teacher else None,generator_cursor=generator.cursor if generator else None,
                generator_counts=dict(generator.counts) if generator else {})
            commit(out,meta,serialization.to_bytes(state),memory,seen)
        def checkpoint(update):
            label=f'u{update:05d}';dest=out/'checkpoints'/f'{label}.safetensors'
            save_policy(state.params,dest)
            result=dict(update=update,ppo_steps=update*UNIT,checkpoint=dest.name,target_steps=marks[update],elapsed_seconds=elapsed_now())
            if dataset:
                with tracker.timer('evaluation'):
                    metrics,rank,score,steps=evaluate(episode,state.params,dataset[0],94094,94095)
                    tracker.add('evaluation',len(dataset[0])*20*250,steps)
                    buf=io.BytesIO();np.savez_compressed(buf,rank=rank,score=score,action_id=dataset[1]);atomic(out/'metrics'/f'{label}.npz',buf.getvalue())
                result.update(metrics,success=metrics['mean_success'])
            result.update(budget=tracker.report(),elapsed_seconds=elapsed_now())
            write(out/'metrics'/f'{label}.json',result)
        if not resume:
            checkpoint(0);snapshot()
        completed=0
        with (generator if is_tgs else nullcontext()):
            while u<updates:
                began=time.monotonic();pool_key,key=jax.random.split(pool_key)
                if is_tgs:
                    before=tracker.data['structural_screen']['seconds'];t=time.perf_counter()
                    def screen(rows,offset):
                        req=[(from_board(r),offset+i,10) for i,r in enumerate(rows)]
                        with tracker.timer('structural_screen'):
                            wins,steps=episode.score(state.params,req,seed,30,cycle)
                        tracker.add('structural_screen',len(req)*2500,steps)
                        return wins,steps
                    replay_before=tracker.data['replay']['seconds']
                    if method=='two_stage_consolidation':
                        def replay(rows,chunk):
                            req=[(r,i,10) for i,r in enumerate(rows)]
                            with tracker.timer('replay'):
                                wins,steps=episode.score(state.params,req,seed,31000+chunk,cycle)
                            tracker.add('replay',len(req)*2500,steps)
                            return np.asarray(wins,dtype=np.float32)/10,steps
                        selected,info=refresh(teacher,generator,seen,screen,
                            lambda rows,k:curate(rows,k,memory,replay,replay_rng,config.get('consolidation_ranking','CURRENT_L')))
                    else:
                        selected,info=refresh(teacher,generator,seen,screen)
                        selected=[from_board(r) for r in selected]
                    tracker.data['generation']['seconds']+=max(0.,time.perf_counter()-t-(tracker.data['structural_screen']['seconds']-before)-(tracker.data['replay']['seconds']-replay_before))
                else:
                    with tracker.timer('pool'):rows,p,steps=scorer.fresh(state.params,key)
                    tracker.add('pool',steps)
                    if method=='learning_bands':
                        before=tracker.data['replay']['seconds'];t=time.perf_counter()
                        def replay(rows,chunk):
                            with tracker.timer('replay'):rates,steps=scorer.replay(state.params,jax.random.fold_in(key,100+chunk),rows)
                            tracker.add('replay',steps)
                            return rates,steps
                        selected,info=select_bands(rows,p,bands,memory,replay,replay_rng)
                        tracker.data['curation']['seconds']+=max(0.,time.perf_counter()-t-(tracker.data['replay']['seconds']-before))
                    else:
                        with tracker.timer('curation'):
                            selected,rates,_=select_sfl(rows,p)
                            info=dict(mean_L=float(np.mean(rates*(1-rates))),pool_frontier=int(((p>=.4)&(p<=.6)).sum()),frontier_fraction=float(np.mean((rates>=.4)&(rates<=.6))))
                        if method=='g12':
                            t=time.perf_counter();before=sum(tracker.data[k]['seconds'] for k in ('mutation_screen','confirmation'))
                            def score(req,phase,domain):
                                with tracker.timer(phase):wins,steps=episode.score(state.params,req,seed,domain,cycle)
                                tracker.add(phase,sum(n*250 for _,_,n in req),steps)
                                return wins,steps
                            selected,edit,audit=mutate(selected,rates,seed,cycle,lambda r:score(r,'mutation_screen',81004),lambda r:score(r,'confirmation',81006))
                            tracker.data['generation']['seconds']+=max(0.,time.perf_counter()-t-(sum(tracker.data[k]['seconds'] for k in ('mutation_screen','confirmation'))-before))
                            info['edits']=edit
                            atomic(out/'audits'/f'g12_{cycle:04d}.json.gz',gzip.compress(json.dumps(audit,separators=(',',':'),allow_nan=False).encode(),compresslevel=3,mtime=0))
                append(out/'metrics'/'curriculum.jsonl',dict(cycle=cycle,update=u,budget=tracker.report(),**info))
                levels=pack(selected);end=min(u+freq,updates)
                for boundary in sorted(v for v in marks if u<v<end)+[end]:
                    length=boundary-u
                    with tracker.timer('ppo'):
                        (state,train_key),metrics=block(state,train_key,levels,length=length,tgs=is_tgs)
                        data=jax.device_get(metrics)
                    if not all(np.isfinite(v).all() for v in data.values()):raise RuntimeError('Nonfinite PPO metrics')
                    tracker.add('ppo',length*UNIT)
                    # Write all metrics for this block in one operation.
                    with (out/'metrics'/'training.jsonl').open('a') as f:
                        for i in range(length):f.write(json.dumps(dict(update=u+i+1,**{k:float(v[i]) for k,v in data.items()}),allow_nan=False)+'\n')
                    u=boundary
                    if u in marks:checkpoint(u)
                append(out/'metrics'/'progress.jsonl',dict(cycle=cycle,update=u,seconds=time.monotonic()-began,budget=tracker.report()))
                cycle+=1;snapshot();completed+=1
                print(json.dumps(dict(cycle=cycle,update=u,elapsed=elapsed_now(),budget=tracker.report())),flush=True)
                if stop_after_refreshes and completed>=stop_after_refreshes and u<updates:
                    print('STOPPED_AT_COMMITTED_REFRESH',u,flush=True);return
        save_policy(state.params,out/'checkpoints'/'final.safetensors')
        write(out/'exit.json',dict(status='COMPLETED',seconds=elapsed_now(),budget=tracker.report(),updates=u))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resume',type=Path);p.add_argument('--method',choices=METHODS);p.add_argument('--seed',type=int);p.add_argument('--output',type=Path)
    g=p.add_mutually_exclusive_group();g.add_argument('--updates',type=int);g.add_argument('--total-steps',type=int)
    p.add_argument('--checkpoint-interval',type=int);p.add_argument('--bands',type=float,nargs=3,metavar=('LIMIT','LEARNING','CONSOLIDATION'))
    p.add_argument('--limit-target',type=float);p.add_argument('--replay-ranking',choices=('F_MAX','DELTA_L','CURRENT_L'))
    p.add_argument('--generator-workers',type=int);p.add_argument('--heldout',type=Path);p.add_argument('--actor-batch',type=int)
    p.add_argument('--stop-after-refreshes',type=int,default=0,help='Graceful stop at a durable refresh boundary')
    a=p.parse_args()
    args=vars(a).copy();resume=args.pop('resume');stop=args.pop('stop_after_refreshes');out=args.pop('output')
    if stop<0:p.error('Invalid stop count')
    if resume:
        if out is not None or any(v is not None for v in args.values()):p.error('Resume reads the saved configuration; do not override it')
        run(read(resume/'manifest.json')['config'],resume,True,stop)
    else:
        if a.method is None or a.seed is None or out is None:p.error('--method, --seed and --output required')
        run(normalize(**{k:v for k,v in args.items() if v is not None}),out,False,stop)
if __name__=='__main__':main()
