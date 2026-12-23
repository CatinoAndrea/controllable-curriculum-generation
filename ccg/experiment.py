"""Sequential, resumable multi-method/seed experiment manager."""
import argparse,json,re,subprocess,sys
from pathlib import Path
import yaml
from ccg.train import normalize
from ccg.utils.storage import read,write,lock
from ccg.utils.manifest import digest,source_hashes

def plan(spec):
    allowed={'name','seeds','updates','total_steps','checkpoint_interval','heldout','generator_workers','actor_batch','methods'}
    if not isinstance(spec,dict) or set(spec)-allowed:raise ValueError('Unknown experiment fields')
    name=spec['name'];seeds=spec['seeds'];methods=spec['methods']
    valid=lambda s:isinstance(s,str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',s)
    if not valid(name) or not isinstance(seeds,list) or not seeds or len(set(seeds))!=len(seeds) or not methods:raise ValueError('Invalid experiment name, seeds or methods')
    shared={k:v for k,v in spec.items() if k not in ('name','seeds','methods')}
    configs=[];labels=set()
    for entry in methods:
        if not isinstance(entry,dict) or set(entry)-{'name','label','allocation','limit_target','replay_ranking'}:raise ValueError('Invalid method fields')
        method=entry['name'];label=entry.get('label',method)
        if not valid(label) or label in labels:raise ValueError('Invalid or duplicate label')
        labels.add(label)
        extra={k:v for k,v in entry.items() if k not in ('name','label','allocation')}
        if 'allocation' in entry:extra['bands']=entry['allocation']
        for seed in seeds:configs.append(dict(label=label,seed=seed,config=normalize(method,seed,**shared,**extra)))
    # Paired order: complete all methods for a seed before starting the next one.
    configs.sort(key=lambda r:seeds.index(r['seed']))
    return dict(name=name,runs=configs)

def argv(config,path):
    c=config
    cmd=[sys.executable,'-m','ccg.train','--method',c['method'],'--seed',str(c['seed']),
        '--total-steps',str(c['requested_steps']),'--checkpoint-interval',str(c['checkpoint_interval']),
        '--generator-workers',str(c['generator_workers']),'--actor-batch',str(c['actor_batch']),'--output',str(path)]
    if c['heldout']:cmd+=['--heldout',c['heldout']]
    if c.get('consolidation_ranking'):
        cmd.extend(['--replay-ranking',c['consolidation_ranking']])
    if c['bands']:
        b=c['bands'];cmd+=['--bands',*[str(b[k]) for k in ('limit','learning','consolidation')],
            '--limit-target',str(b['limit_target']),'--replay-ranking',b['replay_ranking']]
    return cmd

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    spec=plan(yaml.safe_load(a.config.read_text()))
    root=(a.output or Path('artifacts/runs')/spec['name']).resolve()
    if a.dry_run:
        print(json.dumps(dict(output=str(root),**spec),indent=2));return
    # Freeze source and dataset identities for the whole queue, not just individual resumes.
    spec['source_hashes']=source_hashes()
    datasets={}
    for r in spec['runs']:
        d=r['config']['heldout']
        if d and d not in datasets:
            dataset=Path(d);meta=read(dataset/'manifest.json')
            if digest(dataset/'levels.npz')!=meta['sha256']:raise ValueError(f'Invalid held-out dataset: {d}')
            datasets[d]=meta
    spec['datasets']=datasets
    root.mkdir(parents=True,exist_ok=True)
    with lock(root/'experiment.lock'):
        marker=root/'experiment.json'
        if marker.exists():
            if read(marker)!=spec:raise ValueError('Experiment definition differs from existing experiment')
        else:
            if any(p.name!='experiment.lock' for p in root.iterdir()):raise FileExistsError('Refusing to adopt a nonempty experiment directory')
            write(marker,spec)
        for i,r in enumerate(spec['runs'],1):
            c=r['config'];path=root/r['label']/f"seed{r['seed']}"
            if path.exists():
                old=read(path/'manifest.json')
                if old['config']!=c or old['source_hashes']!=spec['source_hashes']:raise ValueError(f'Run configuration or code differs: {path}')
                if c['heldout']:
                    dataset=Path(c['heldout'])
                    if spec['datasets'][c['heldout']]!=old['dataset']:
                        raise ValueError(f'Held-out dataset changed: {path}')
                if (path/'exit.json').exists() and read(path/'exit.json').get('status')=='COMPLETED':
                    print(f'[{i}/{len(spec["runs"])}] SKIP {path}',flush=True);continue
                command=[sys.executable,'-m','ccg.train','--resume',str(path)]
            else:command=argv(c,path)
            print(f'[{i}/{len(spec["runs"])}] RUN {path}',flush=True)
            subprocess.run(command,check=True)
            if not (path/'exit.json').exists() or read(path/'exit.json').get('status')!='COMPLETED':
                raise RuntimeError(f'Run not completed: {path}')
        print('EXPERIMENT_COMPLETED',root,flush=True)
if __name__=='__main__':main()
