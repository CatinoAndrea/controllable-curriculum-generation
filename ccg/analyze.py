"""Aggregate completed experiments; paired uncertainty and static research plots."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import t
from ccg.utils.storage import read,write

def stats(values):
    a=np.asarray(values,dtype=float);n=len(a)
    if not n:return dict(n=0,mean=None,std=None,ci95_low=None,ci95_high=None)
    m=float(a.mean())
    if n==1:return dict(n=1,mean=m,std=None,ci95_low=None,ci95_high=None)
    sd=float(a.std(ddof=1));half=float(t.ppf(.975,n-1)*sd/np.sqrt(n))
    return dict(n=n,mean=m,std=sd,ci95_low=m-half,ci95_high=m+half)

def csv_write(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    if not fields:Path(path).write_text('');return
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def lines(path):
    if path.exists():
        with path.open() as f:
            for line in f:yield json.loads(line)

def metrics(point):
    b=point['budget'];out=dict(ppo_steps=point['ppo_steps'],training_requested=b['training_requested'],
        training_executed=b['training_executed'],total_requested=b['total_requested'],total_executed=b['total_executed'],
        training_seconds=b['training_seconds'],wall_seconds=point['elapsed_seconds'])
    for p,v in b['phases'].items():
        out.update({f'{p}_{k}':v[k] for k in ('requested','executed','seconds')})
    if 'mean_success' in point:
        out['mean_success']=point['mean_success']
        for q,m in point['lower_tail'].items():
            for kind in ('empirical_cvar','independent_lower_tail'):out[f'{kind}_{q}']=m[kind]
    return out

def collect(root):
    spec=read(root/'experiment.json');points=[];curriculum=[];targets=[];runs=[];missing=[]
    for r in spec['runs']:
        label,seed=r['label'],r['seed'];p=root/label/f'seed{seed}'
        if not (p/'exit.json').is_file() or read(p/'exit.json').get('status')!='COMPLETED':
            missing.append(dict(label=label,seed=seed));continue
        if spec.get('groups') and not (p/'campaign_complete.json').is_file():
            missing.append(dict(label=label,seed=seed));continue
        man=read(p/'manifest.json')
        if man['config']!=r['config']:raise ValueError(f'Run contract differs: {p}')
        ds=man['dataset']['sha256'] if man['dataset'] else 'none'
        common=dict(label=label,seed=seed,method=r['config']['method'],dataset=ds)
        exit=read(p/'exit.json');run_points=[]
        for f in sorted((p/'metrics').glob('u*.json')):
            m=read(f);item=dict(**common,target_steps=m['target_steps'],update=m['update'],**metrics(m))
            points.append(item);run_points.append(item)
        if not run_points or run_points[-1]['update']!=r['config']['updates']:raise RuntimeError(f'Missing final milestone: {p}')
        runs.append(dict(**common,wall_seconds=exit['seconds'],points=run_points))
        checkpoints = {f"u{point['update']:05d}": point for point in run_points}
        for evaluation_file in sorted((p / 'external_evaluation').glob('*/metrics.json')):
            evaluation = read(evaluation_file)
            dataset = evaluation['dataset']['sha256']
            if set(evaluation['models']) != set(checkpoints):
                raise ValueError(f'External evaluation checkpoint mismatch: {evaluation_file}')
            external_points = []
            for checkpoint, model in sorted(evaluation['models'].items()):
                item = dict(
                    checkpoints[checkpoint], dataset=dataset, mean_success=model['mean_success'],
                    external_evaluation_executed=model['executed_steps'],
                )
                for key in list(item):
                    if key.startswith(('empirical_cvar_', 'independent_lower_tail_')):
                        del item[key]
                for fraction, tail in model['lower_tail'].items():
                    for metric in ('empirical_cvar', 'independent_lower_tail'):
                        item[f'{metric}_{fraction}'] = tail[metric]
                external_points.append(item)
            points.extend(external_points)
            runs.append(dict(common, dataset=dataset, wall_seconds=exit['seconds'], points=external_points))
        for rec in lines(p/'metrics'/'curriculum.jsonl'):
            row=dict(**common,cycle=rec['cycle'],update=rec['update'],ppo_steps=rec['update']*65536)
            row.update({k:v for k,v in rec.items() if k not in ('cycle','update','budget','edits') and isinstance(v,(str,int,float,bool,type(None)))})
            if 'edits' in rec:
                row.update({'edit_'+k:v for k,v in rec['edits'].items() if isinstance(v,(int,float,bool,type(None)))})
                for d,v in rec['edits']['depth'].items():
                    row.update({f'edit_depth_{d}_{k}':x for k,x in v.items()})
            curriculum.append(row)
            if 'target_mean_L' in rec:
                for i,l in enumerate(rec['target_mean_L']):
                    targets.append(dict(**common,cycle=rec['cycle'],target=i,mean_L=l,
                        probability=rec['target_probabilities'][i],candidates=rec['candidate_target_counts'][i],
                        selected=rec['selected_target_counts'][i]))
    return spec,points,curriculum,targets,runs,missing

def aggregate(points,baseline):
    groups=defaultdict(list);pairs=defaultdict(list);by={}
    for p in points:
        key=(p['label'],p['seed'],p['dataset'],p['target_steps'],p['update'])
        by[key]=p
        for k,v in p.items():
            if k not in ('label','seed','dataset','method','target_steps','update') and isinstance(v,(float,int)):
                groups[p['label'],p['dataset'],p['target_steps'],p['update'],k].append(v)
    for p in points:
        if p['label']==baseline:continue
        old=by.get((baseline,p['seed'],p['dataset'],p['target_steps'],p['update']))
        if old is None:continue
        for k,v in p.items():
            if k not in ('label','seed','dataset','method','target_steps','update') and isinstance(v,(int,float)) and isinstance(old.get(k),(float,int)):
                pairs[p['label'],p['dataset'],p['target_steps'],p['update'],k].append(v-old[k])
    def rows(g,paired=False):
        return [dict(label=l,dataset=d,target_steps=s,update=u,metric=m,**({'baseline':baseline} if paired else {}),**stats(v))
                for (l,d,s,u,m),v in sorted(g.items())]
    return rows(groups),rows(pairs,True)

AXES=('ppo_steps','training_requested','training_executed','wall_seconds')
def curves(runs,baseline,thresholds):
    """Trapezoid AUC over common observed support, no extrapolation."""
    groups=defaultdict(list)
    for r in runs:
        pts=[p for p in r['points'] if 'mean_success' in p]
        if len(pts)>=2:groups[r['dataset']].append((r,pts))
    auc=[];crossings=[];curve_rows=[];paired=[]
    for ds,rr in groups.items():
        for axis in AXES:
            lo=max(pts[0][axis] for _,pts in rr);hi=min(pts[-1][axis] for _,pts in rr)
            if hi<=lo:continue
            grid=np.unique(np.concatenate(([lo,hi],*[np.asarray([p[axis] for p in pts if lo<=p[axis]<=hi]) for _,pts in rr])))
            vals={};by_label=defaultdict(list)
            for r,pts in rr:
                x=np.array([p[axis] for p in pts]);y=np.array([p['mean_success'] for p in pts])
                if np.any(np.diff(x)<=0):raise ValueError(f'Nonincreasing learning axis {axis}')
                yy=np.interp(grid,x,y);v=float(np.trapz(yy,grid)/(hi-lo));key=(r['label'],r['seed'])
                vals[key]=v;by_label[r['label']].append(yy)
                auc.append(dict(label=r['label'],seed=r['seed'],dataset=ds,axis=axis,start=lo,end=hi,normalized_auc=v))
                for threshold in thresholds:
                    hit=next((float(p[axis]) for p in pts if p['mean_success']>=threshold),None)
                    crossings.append(dict(label=r['label'],seed=r['seed'],dataset=ds,axis=axis,threshold=threshold,
                        first_observed=hit,reached=hit is not None,observed_until=float(x[-1])))
            for label,ys in by_label.items():
                for j,x in enumerate(grid):curve_rows.append(dict(label=label,dataset=ds,axis=axis,x=float(x),**stats([y[j] for y in ys])))
                differences=[v-vals[baseline,seed] for (l,seed),v in vals.items() if l==label and l!=baseline and (baseline,seed) in vals]
                if differences:paired.append(dict(label=label,baseline=baseline,dataset=ds,axis=axis,start=lo,end=hi,metric='normalized_auc',**stats(differences)))
    return auc,crossings,curve_rows,paired

def curriculum_summary(rows):
    # First aggregate within each seed; only then aggregate across seeds.
    per=defaultdict(list)
    for r in rows:
        for k,v in r.items():
            if k not in ('seed','cycle','update','ppo_steps') and isinstance(v,(float,int)) and not isinstance(v,bool):
                per[r['label'],r['seed'],r['dataset'],k].append(v)
    agg=defaultdict(list)
    for (l,s,d,k),v in per.items():agg[l,d,k].append(float(np.mean(v)))
    return [dict(label=l,dataset=d,metric=k,**stats(v)) for (l,d,k),v in sorted(agg.items())]

def plots(root,rows):
    if not rows:return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups=defaultdict(list)
    for r in rows:groups[r['dataset'],r['axis'],r['label']].append(r)
    for ds,axis in sorted({(d,a) for d,a,_ in groups}):
        fig,ax=plt.subplots(figsize=(7,4.2))
        scale=3600 if axis=='wall_seconds' else 1e6
        for d,a,l in sorted(groups):
            if (d,a)!=(ds,axis):continue
            rr=groups[d,a,l];x=np.array([r['x']/scale for r in rr]);y=np.array([r['mean'] for r in rr])
            line,=ax.plot(x,y,label=l)
            if all(r['ci95_low'] is not None for r in rr):
                ax.fill_between(x,[max(0,r['ci95_low']) for r in rr],[min(1,r['ci95_high']) for r in rr],alpha=.15,color=line.get_color())
        ax.set(xlabel={'ppo_steps':'PPO steps (M)','training_requested':'Training interactions (M)','training_executed':'Executed training transitions (M)','wall_seconds':'Elapsed time (h)'}[axis],ylabel='Held-out mean success',ylim=(0,1.02))
        ax.legend();ax.grid(alpha=.2);fig.tight_layout()
        for ext in ('png','pdf'):fig.savefig(root/f'learning_{axis}_{ds[:8]}.{ext}',dpi=180)
        plt.close(fig)

def final_holm(paired):
    """Adjust the final mean-success and Worst 1% tests as one family."""
    metrics = {'mean_success', 'independent_lower_tail_0.01'}
    final = {}
    for row in paired:
        if row['metric'] not in metrics or row['n'] < 2:
            continue
        key = tuple(row[k] for k in ('label', 'baseline', 'dataset', 'metric'))
        if key not in final or row['update'] > final[key]['update']:
            final[key] = row
    tests = []
    for row in final.values():
        se = row['std'] / np.sqrt(row['n'])
        if se > 0:
            p = float(2 * t.sf(abs(row['mean']) / se, row['n'] - 1))
        else:
            p = 0.0 if row['mean'] else 1.0
        tests.append(dict(row, p=p))
    adjusted = 0.0
    for i, row in enumerate(sorted(tests, key=lambda r: r['p'])):
        adjusted = max(adjusted, min(1.0, (len(tests) - i) * row['p']))
        row['p_holm'] = adjusted
    return tests

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--experiment',type=Path,required=True)
    p.add_argument('--output',type=Path);p.add_argument('--baseline');p.add_argument('--threshold',type=float,action='append')
    p.add_argument('--no-plots',action='store_true');a=p.parse_args()
    thresholds=a.threshold or [.5,.8,.9,.95]
    if any(not 0<x<=1 for x in thresholds):raise ValueError('Invalid thresholds')
    spec,points,cur,targets,runs,missing=collect(a.experiment)
    labels=list(dict.fromkeys(r['label'] for r in spec['runs']))
    baseline=a.baseline or ('sfl' if 'sfl' in labels else 'uniform' if 'uniform' in labels else labels[0])
    if baseline not in labels:raise ValueError('Unknown baseline')
    if not points:raise ValueError('No completed runs')
    root=a.output or a.experiment/'analysis';root.mkdir(parents=True,exist_ok=False)
    if not a.baseline and spec.get('groups'):
        summary, _ = aggregate(points, None)
        auc, cross, curves_rows, _ = curves(runs, None, thresholds)
        paired, paired_auc = [], []
        for group, methods in spec['groups'].items():
            _, differences = aggregate([row for row in points if row['label'] in methods], methods[0])
            _, _, _, auc_differences = curves([run for run in runs if run['label'] in methods], methods[0], thresholds)
            paired.extend(dict(row, comparison_group=group) for row in differences)
            paired_auc.extend(dict(row, comparison_group=group) for row in auc_differences)
        baseline = None
    else:
        summary, paired = aggregate(points, baseline)
        auc, cross, curves_rows, paired_auc = curves(runs, baseline, thresholds)
    quality=curriculum_summary(cur)
    datasets={'checkpoints':points,'summary':summary,'paired':paired,'curriculum':cur,'curriculum_summary':quality,
              'final_holm':final_holm(paired) if not missing else [],'targets':targets,'auc':auc,'thresholds':cross,'learning_curves':curves_rows,'paired_auc':paired_auc}
    for name,rows in datasets.items():csv_write(root/(name+'.csv'),rows)
    write(root/'report.json',dict(baseline=baseline,completed=len(spec['runs'])-len(missing),missing=missing,summary=summary,paired=paired,
        curriculum_summary=quality,paired_auc=paired_auc,protocol='95% Student-t intervals across seeds; matched seed deltas; normalized trapezoid AUC on common observed support; thresholds at first measured crossing'))
    if not a.no_plots:plots(root,curves_rows)
    print('ANALYSIS_COMPLETE',root,'runs',len(spec['runs'])-len(missing),'missing',len(missing),flush=True)
if __name__=='__main__':main()
