"""Joint evaluation tables for the paper; matched comparisons on each dataset."""
import argparse,json
from pathlib import Path
import numpy as np
from ccg.analyze import aggregate,curves,plots,csv_write,curriculum_summary,metrics,lines
from ccg.utils.storage import read,write
from ccg.evaluation.datasets import PREFABS

def analyze(root):
    root=Path(root);spec=read(root/'campaign.json');points=[];curriculum=[];targets=[];prefabs=[];complete=[]
    for r in spec['runs']:
        path=root/'runs'/r['label']/f"seed{r['seed']}"
        if not (path/'paper_complete.json').exists():continue
        complete.append((r['label'],r['seed']))
        primary=r['primary'];common=dict(label=r['label'],seed=r['seed'],method=r['config']['method'])
        external={n:read(path/'external_evaluation'/n/'metrics.json') for n in spec['datasets'] if n!=primary}
        for f in sorted((path/'metrics').glob('u*.json')):
            m=read(f);base=dict(**common,target_steps=m['target_steps'],update=m['update'],**metrics(m))
            for n in spec['datasets']:
                d=spec['datasets'][n]
                point=dict(base,dataset=n)
                if n!=primary:
                    for k in list(point):
                        if k=='mean_success' or k.startswith(('empirical_cvar_','independent_lower_tail_')):point.pop(k)
                    e=external[n]['models'][f.stem];point['mean_success']=e['mean_success']
                    if n!='jaxued8':
                        for q,v in e['lower_tail'].items():
                            for kind in ('empirical_cvar','independent_lower_tail'):point[f'{kind}_{q}']=v[kind]
                    else:
                        with np.load(path/'external_evaluation'/n/(f.stem+'.npz'),allow_pickle=False) as z:
                            for name,rate in zip(PREFABS,z['score']):prefabs.append(dict(**common,update=m['update'],target_steps=m['target_steps'],prefab=name,success=float(rate)))
                points.append(point)
        for rec in lines(path/'metrics'/'curriculum.jsonl'):
            row=dict(**common,dataset=primary,cycle=rec['cycle'],update=rec['update'],ppo_steps=rec['update']*65536)
            row.update({k:v for k,v in rec.items() if k not in ('cycle','update','budget','edits') and isinstance(v,(str,int,float,bool,type(None)))})
            if 'edits' in rec:
                row.update({'edit_'+k:v for k,v in rec['edits'].items() if isinstance(v,(int,float,bool,type(None)))})
                for d,v in rec['edits']['depth'].items():row.update({f'edit_depth_{d}_{k}':x for k,x in v.items()})
            curriculum.append(row)
            if 'target_mean_L' in rec:
                for i,l in enumerate(rec['target_mean_L']):targets.append(dict(**common,cycle=rec['cycle'],target=i,mean_L=l,
                    probability=rec['target_probabilities'][i],candidates=rec['candidate_target_counts'][i],selected=rec['selected_target_counts'][i]))
    output=root/'analysis';output.mkdir(exist_ok=True)
    for n,rows in [('all_checkpoints',points),('prefab_success',prefabs),('all_curriculum',curriculum),('target_allocation',targets)]:csv_write(output/(n+'.csv'),rows)
    for name,labels in spec['groups'].items():
        d=output/name.replace(' ','_');d.mkdir(exist_ok=True)
        p=[r for r in points if r['label'] in labels];c=[r for r in curriculum if r['label'] in labels]
        summary,paired=aggregate(p,labels[0])
        runs=[]
        for label in labels:
            for seed in {r['seed'] for r in p if r['label']==label}:
                for ds in spec['datasets']:
                    pts=sorted([r for r in p if r['label']==label and r['seed']==seed and r['dataset']==ds],key=lambda x:x['update'])
                    if pts:runs.append(dict(label=label,seed=seed,dataset=ds,points=pts))
        auc,cross,curve,pa=curves(runs,labels[0],[.5,.8,.9,.95])
        for fn,rows in [('summary',summary),('paired',paired),('auc',auc),('thresholds',cross),('learning_curves',curve),('paired_auc',pa),('curriculum_summary',curriculum_summary(c))]:csv_write(d/(fn+'.csv'),rows)
        plots(d,curve)
    write(output/'report.json',dict(completed=len(complete),expected=len(spec['runs']),completed_runs=complete,groups=spec['groups'],
        note='Primary and cross-dataset scores use identical policy milestones. JaxUED8 is a fixed eight-map benchmark; no population CVaR is claimed. Training budgets exclude confirmation and held-out diagnostic interactions. Elapsed time is primary-training wall time, not external evaluation wall time.'))
    print('PAPER_ANALYSIS_COMPLETE',len(complete),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,required=True);a=p.parse_args();analyze(a.campaign)
