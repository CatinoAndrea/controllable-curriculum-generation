"""Frozen paper campaign: shared baselines, independent evaluations and durable queue.

All paths are local. Only one GPU worker may own a campaign root at a time.
"""
import argparse,json,os,re,shutil,subprocess,sys,time
from pathlib import Path
import yaml
from ccg.train import normalize
from ccg.experiment import argv
from ccg.utils.storage import read,write,lock
from ccg.utils.manifest import source_hashes,digest,git_info
from ccg.utils.checkpoints import milestones

def plan(spec,root):
    root=Path(root).resolve()
    shared={k:spec[k] for k in ('total_steps','checkpoint_interval','generator_workers','actor_batch')}
    datasets={k:dict(v,path=str(root/'datasets'/k)) for k,v in spec['datasets'].items()}
    if set(datasets) not in ({'sfl','tgs'},{'sfl','tgs','jaxued8'}):raise ValueError('SFL and TGS evaluation datasets required')
    if datasets['sfl']['episodes']!=10 or datasets['tgs']['episodes']!=10:raise ValueError('Primary evaluation uses 10 episodes per pass')
    if 'jaxued8' in datasets and datasets['jaxued8']['count']!=8:raise ValueError('Eight canonical prefabs required')
    labels=set();runs=[]
    seeds=spec['seeds']
    if not seeds or len(set(seeds))!=len(seeds):raise ValueError('Duplicate seeds')
    for m in spec['methods']:
        label=m['label'];primary=m['primary']
        if not re.fullmatch(r'[A-Za-z0-9_-]+',label) or label in labels:raise ValueError('Invalid label')
        labels.add(label)
        if primary not in ('sfl','tgs') or (m['name'] in ('uniform','two_stage','two_stage_consolidation'))!=(primary=='tgs'):raise ValueError('Incorrect primary dataset')
        extra={k:m[k] for k in ('limit_target','replay_ranking') if k in m}
        if 'allocation' in m:extra['bands']=m['allocation']
        for seed in seeds:
            cfg=normalize(m['name'],seed,heldout=datasets[primary]['path'],**shared,**extra)
            runs.append(dict(label=label,seed=seed,primary=primary,config=cfg))
    runs.sort(key=lambda r:seeds.index(r['seed']))
    if any(not members or not set(members)<=labels for members in spec['groups'].values()):raise ValueError('Invalid comparison group')
    return dict(name=spec['name'],runs=runs,groups=spec['groups'],datasets=datasets,source_hashes=source_hashes(),
        git=git_info(),image=os.environ.get('CCG_IMAGE_ID'),protocol_sha256=None)

def state(root,phase,**kwargs):
    write(root/'status.json',dict(phase=phase,timestamp=time.time(),**kwargs))

def generate_datasets(root,p):
    from ccg.evaluation.validate_datasets import validate
    for name,d in p['datasets'].items():
        path=Path(d['path'])
        state(root,'dataset_generation',dataset=name)
        if not path.exists():
            tmp=path.with_name('.'+path.name+'.building')
            if tmp.exists():shutil.rmtree(tmp)
            subprocess.run([sys.executable,'-m','ccg.evaluation.datasets','--distribution',name,'--count',str(d['count']),
                '--seed',str(d['seed']),'--workers','4','--output',str(tmp)],check=True)
            os.replace(tmp,path)
        state(root,'dataset_validation',dataset=name)
        meta=validate(path)
        if meta['count']!=d['count'] or meta['seed']!=d['seed'] or meta['distribution']!=name:raise ValueError('Dataset specification mismatch')
        write(root/'datasets'/f'{name}_validation.json',meta)
        d['sha256']=meta['sha256']
        print('DATASET_VALIDATED',name,meta['validated'],meta['sha256'],flush=True)

def evaluate_secondary(root,run,p,path,name):
    d=p['datasets'][name]
    out=path/'external_evaluation'/name
    c=run['config'];marks=milestones(c['updates'],c['checkpoint_interval'],c['requested_steps'])
    expected={f'u{u:05d}':digest(path/'checkpoints'/f'u{u:05d}.safetensors') for u in marks}
    if out.exists():
        m=read(out/'metrics.json')
        if m['dataset']['sha256']!=d['sha256'] or m['episodes']!=d['episodes'] or {k:v['checkpoint_sha256'] for k,v in m['models'].items()}!=expected:
            raise ValueError(f'External evaluation contract mismatch: {out}')
        return
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_name('.'+name+'.building')
    if tmp.exists():shutil.rmtree(tmp)
    cmd=[sys.executable,'-m','ccg.evaluation.evaluate','--dataset',d['path'],'--output',str(tmp),'--episodes',str(d['episodes']),
         '--actor-batch',str(c['actor_batch'])]
    for label in sorted(expected):cmd+=['--model',f'{label}={path}/checkpoints/{label}.safetensors']
    subprocess.run(cmd,check=True)
    m=read(tmp/'metrics.json')
    if m['dataset']['sha256']!=d['sha256'] or set(m['models'])!=set(expected):raise ValueError('Incomplete external evaluation')
    os.replace(tmp,out)

def run_campaign(root,p):
    # This file allows the existing analyzer to read the primary datasets.
    runroot=root/'runs';runroot.mkdir(exist_ok=True)
    exp=dict(name=p['name'],runs=[{k:r[k] for k in ('label','seed','config')} for r in p['runs']],
        source_hashes=p['source_hashes'],datasets={d['path']:read(Path(d['path'])/'manifest.json') for d in p['datasets'].values()})
    marker=runroot/'experiment.json'
    if marker.exists() and read(marker)!=exp:raise ValueError('Run plan changed')
    if not marker.exists():write(marker,exp)
    for i,r in enumerate(p['runs'],1):
        c=r['config'];path=runroot/r['label']/f"seed{r['seed']}"
        detail=dict(index=i,total=len(p['runs']),label=r['label'],seed=r['seed'])
        was_complete=(path/'paper_complete.json').exists()
        state(root,'training',**detail)
        if path.exists():
            old=read(path/'manifest.json')
            if old['config']!=c or old['source_hashes']!=p['source_hashes'] or old['dataset']['sha256']!=p['datasets'][r['primary']]['sha256']:
                raise ValueError('Run manifest mismatch')
            done=(path/'exit.json').exists() and read(path/'exit.json').get('status')=='COMPLETED'
            cmd=None if done else [sys.executable,'-m','ccg.train','--resume',str(path)]
        else:cmd=argv(c,path)
        print('RUN',i,r['label'],r['seed'],flush=True)
        if cmd:subprocess.run(cmd,check=True)
        if read(path/'exit.json')['status']!='COMPLETED':raise RuntimeError('Incomplete training')
        for name in p['datasets']:
            if name==r['primary']:continue
            state(root,'evaluation',dataset=name,**detail)
            evaluate_secondary(root,r,p,path,name)
        write(path/'paper_complete.json',dict(status='COMPLETED',timestamp=time.time(),datasets=list(p['datasets'])))
        print('SKIP_VERIFIED' if was_complete else 'COMPLETE',i,r['label'],r['seed'],flush=True)
    state(root,'analysis')
    from ccg.paper_analysis import analyze
    analyze(root)
    state(root,'complete',total=len(p['runs']))

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--config',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a.add_argument('--plan-only',action='store_true');args=a.parse_args()
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    p=plan(yaml.safe_load(args.config.read_text()),root);p['protocol_sha256']=digest(args.config)
    if args.plan_only:
        print(json.dumps(p,indent=2));return
    with lock(root/'campaign.lock'):
        if p['git']['dirty'] or not p['git']['commit']:raise RuntimeError('Paper campaign requires a clean Git commit')
        marker=root/'campaign.json'
        try:
            if marker.exists():
                old=read(marker)
                comparable=json.loads(json.dumps(old))
                for d in comparable['datasets'].values():d.pop('sha256',None)
                if comparable!=p:raise ValueError('Frozen campaign plan changed')
            else:write(marker,p)
            generate_datasets(root,p)
            if marker.exists():
                old=read(marker)
                for k,v in old['datasets'].items():
                    if v.get('sha256') and v['sha256']!=p['datasets'][k]['sha256']:raise ValueError('Frozen dataset changed')
            write(marker,p)
            if (root/'require_capacity_check').exists():
                from ccg.evaluation.capacity_check import check
                state(root,'capacity_validation')
                report=check(Path(p['datasets']['tgs']['path']))
                write(root/'capacity_validation.json',report)
            run_campaign(root,p)
        except BaseException as e:
            previous=read(root/'status.json') if (root/'status.json').exists() else {}
            state(root,'failed',error=repr(e),previous=previous)
            raise
if __name__=='__main__':main()
