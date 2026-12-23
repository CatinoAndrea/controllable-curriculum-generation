"""Rebuild all numerical tables and figures in this manuscript from archived seed-level checkpoint records."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_1samp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import itertools, json

ROOT=Path(__file__).resolve().parent
D=pd.read_csv(ROOT/'data/CCG_110_Run_Checkpoints.csv')
M=['sfl','bands_f_max','bands_delta_l','bands_current_l','bands_limit_only','bands_replay_only','g12','uniform','two_stage','two_stage_consolidation','two_stage_consolidation_current_l']
N=['SFL','Bands F-max','Bands $\\Delta L$','Bands Current-L','Bands Limit-only','Bands Replay-only','G12','Uniform','Two Stage','TS + Cons. F-max','TS + Cons. Current-L']
names=dict(zip(M,N))
metrics=['success_rate','worst_0.1','worst_1','worst_5','worst_10','cvar_0.1','cvar_1','cvar_5','cvar_10']
assert len(D)==1540 and not D.duplicated(['method','seed','dataset','update']).any()
assert set(D.method)==set(M) and not D[metrics].isna().any().any()
assert D.groupby(['method','seed','dataset']).size().eq(7).all()
assert D.groupby(['method','seed']).dataset.nunique().eq(2).all()
assert D.groupby(['method','seed']).final_checkpoint_sha256.nunique().eq(1).all()
assert D[metrics].apply(lambda x:x.between(0,1).all()).all()
assert D.groupby(['method','seed','dataset']).ppo_steps.max().eq(299958272).all()
D[metrics]*=100
F=D[D['update']==4577].copy()
T=ROOT/'tables'; T.mkdir(exist_ok=True)
def est(vals):
    v=np.asarray(vals); n=len(v); m=v.mean(); s=v.std(ddof=1); h=t.ppf(.975,n-1)*s/np.sqrt(n)
    return dict(n=n,mean=float(m),sd=float(s),lower=float(m-h),upper=float(m+h),half=float(h))
def delta(a,b,metric,ds,data=F,seeds=None):
    a=data[(data.method==a)&(data.dataset==ds)].set_index('seed')[metric]
    b=data[(data.method==b)&(data.dataset==ds)].set_index('seed')[metric]
    v=(a-b).dropna()
    if seeds is not None: v=v.loc[seeds]
    d=est(v); d['p']=float(ttest_1samp(v,0).pvalue)
    ss=np.asarray(v)
    signs=np.array(list(itertools.product([-1,1],repeat=len(ss))))
    d['signflip_p']=float(np.mean(np.abs(signs@ss)>=abs(ss.sum())-1e-10))
    d['wins']=int((ss>0).sum())
    return d
def interval(d,digits=2):
    return f"${d['mean']:+.{digits}f}$ [{d['lower']:+.{digits}f}, {d['upper']:+.{digits}f}]"
def pm(d,digits=2):
    return f"${d['mean']:.{digits}f}\\pm{d['half']:.{digits}f}$"
def save(name,rows):
    (T/(name+'.tex')).write_text('\n'.join(' & '.join(map(str,row))+r' \\' for row in rows)+'\n')
def pval(x): return f'{x:.3f}' if x>=.001 else r'$<.001$'
summary=[]
for ds in ['sfl','tgs']:
    r=[];tails=[]
    for m in M:
        g=F[(F.method==m)&(F.dataset==ds)]
        for k in metrics:summary.append(dict(method=m,dataset=ds,metric=k,**est(g[k])))
        r.append([names[m]]+[pm(est(g[k]),3 if k=='success_rate' else 2) for k in ['success_rate','worst_0.1','worst_1','cvar_0.1','cvar_1']])
        tails.append([names[m]]+[pm(est(g[k])) for k in ['worst_5','worst_10','cvar_5','cvar_10']])
    save('final_'+ds,r);save('tail_'+ds,tails)
pd.DataFrame(summary).to_csv(ROOT/'data/final_summary.csv',index=False)
contrasts=[(m,'sfl') for m in M[1:7]]+[('two_stage','uniform'),('two_stage_consolidation','two_stage'),('two_stage_consolidation_current_l','two_stage'),('two_stage_consolidation_current_l','two_stage_consolidation')]
short=['F-max -- SFL','$\\Delta L$ -- SFL','Current-L -- SFL','Limit-only -- SFL','Replay-only -- SFL','G12 -- SFL','Two Stage -- Uniform','Cons. F-max -- Two Stage','Cons. Current-L -- Two Stage','Cons. Current-L -- F-max']
# One exploratory family, including the two new contrasts.
tests=[]
for a,b in contrasts:
 for ds in ['sfl','tgs']:
  for k in ['success_rate','worst_1']:
   tests.append(dict(a=a,b=b,dataset=ds,metric=k,**delta(a,b,k,ds)))
ix=np.argsort([x['p'] for x in tests]);q=0
for rank,i in enumerate(ix):
 q=max(q,min(1,(len(tests)-rank)*tests[i]['p']));tests[i]['holm']=q
lookup={(x['a'],x['b'],x['dataset'],x['metric']):x for x in tests}
allcontr=[]
extras=[('bands_current_l','bands_f_max'),('bands_delta_l','bands_f_max'),('bands_replay_only','bands_limit_only'),('g12','bands_current_l'),('g12','bands_replay_only'),('two_stage_consolidation','uniform'),('two_stage_consolidation_current_l','uniform')]
for a,b in contrasts+extras:
 for ds in ['sfl','tgs']:
  for k in metrics:
   d=lookup.get((a,b,ds,k)) or delta(a,b,k,ds)
   allcontr.append(dict(a=a,b=b,dataset=ds,metric=k)|d)
pd.DataFrame(allcontr).to_csv(ROOT/'data/paired_contrasts.csv',index=False)
for ds in ['sfl','tgs']:
 r=[]
 for i,(a,b) in enumerate(contrasts):
  s=lookup[a,b,ds,'success_rate'];w=lookup[a,b,ds,'worst_1'];c=delta(a,b,'cvar_1',ds)
  r.append([short[i],interval(s,3),interval(w),interval(c),pval(s['holm']),pval(w['holm'])])
 save('contrasts_'+ds,r)
 r=[]
 for a,b in extras[:5]:
  r.append([names[a]+' -- '+names[b],interval(delta(a,b,'worst_1',ds)),interval(delta(a,b,'cvar_1',ds))])
 save('ablation_'+ds,r)
# Compute table: primary elapsed standard/frozen groups, executed training incl confirmation.
baseline_budget = F.loc[F.method.eq("sfl"), "all_train_env_steps"].mean()
r=[]
for m in M:
 g=F[(F.method==m)&(F.dataset==F.primary_dataset)]
 base=g[g.xla_mode=='standard'];f=g[g.xla_mode=='frozen']
 def rt(g): return f'{g.primary_elapsed_seconds.mean()/60:.1f} ({len(g)})' if len(g) else '--'
 r.append([names[m],f'{g.all_train_env_steps.mean()/1e9:.3f}',f'{g.confirmation_steps.mean()/1e9:.3f}',f'{g.all_train_env_steps.mean()/baseline_budget:.2f}',rt(f),rt(base)])
save('cost',r)
# XLA matched sensitivity: original homogeneous subsets and additional all-standard rank comparison
r=[]
for i in [2,4,5,6,7,8,9]:
 a,b=contrasts[i]
 for ds in ['sfl','tgs']:
  g=F[(F.dataset==ds)&F.method.isin([a,b])]
  modes=g.pivot(index='seed',columns='method',values='xla_mode')
  z=[]
  for mode in ['frozen','standard']:
   seeds=modes.index[(modes[a]==mode)&(modes[b]==mode)].tolist()
   z.append(interval(delta(a,b,'worst_1',ds,seeds=seeds))+f' ({len(seeds)})' if len(seeds)>1 else '--')
  r.append([short[i],ds.upper(),*z])
save('xla',r)
# Visuals
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.titleweight':'bold','axes.labelsize':9,'legend.fontsize':8,'figure.dpi':160})
colors=['#333333','#9d755d','#b69b3a','#167983','#9a9a9a','#3b9c65','#1854a0','#555555','#a5532c','#70539d','#147c77']
marks=['o','v','^','s','x','D','P','o','s','D','^']
# Forest plot including C1 vs independently ranked tail, contrasts on each distribution
fig,axs=plt.subplots(1,2,figsize=(7.2,4.6),sharey=True,layout='constrained')
for ax,ds in zip(axs,['sfl','tgs']):
 for i,(a,b) in enumerate(contrasts):
  for k,dy,col,mark in [('worst_1',-.13,'#176d87','o'),('cvar_1',.13,'#b66b37','s')]:
   d=delta(a,b,k,ds); y=len(contrasts)-1-i+dy
   ax.errorbar(d['mean'],y,xerr=d['half'],fmt=mark,color=col,ms=4,capsize=2,lw=1)
 ax.axvline(0,color='0.45',lw=1,ls='--');ax.grid(axis='x',alpha=.15);ax.set_title(ds.upper()+'100k');ax.set_xlabel('Paired difference (percentage points)')
axs[0].set_yticks(range(len(short)));axs[0].set_yticklabels(short[::-1],fontsize=7.6)
fig.legend([Line2D([],[],color='#176d87',marker='o'),Line2D([],[],color='#b66b37',marker='s')],['Worst 1%','Empirical CVaR 1%'],loc='outside lower center',ncol=2,frameon=False)
fig.savefig(ROOT/'figures/paired_robustness.pdf',bbox_inches='tight');plt.close(fig)
# Cost vs final robustness labelled by method (two distinct evaluation suites).
fig,axs=plt.subplots(1,2,figsize=(7.2,3.6),sharey=True,layout='constrained')
for ax,ds in zip(axs,['sfl','tgs']):
 for idx,m in enumerate(M):
  g=F[(F.method==m)&(F.dataset==ds)];d=est(g.worst_1)
  ax.errorbar(g.all_train_env_steps.mean()/1e9,d['mean'],yerr=d['half'],fmt=marks[idx],color=colors[idx],capsize=2,ms=5,lw=.9,label=N[idx])
 ax.grid(alpha=.2);ax.set_title(ds.upper()+'100k');ax.set_xlabel('Non-held-out transitions (billions)')
axs[0].set_ylabel('Final Worst 1% (%)')
fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
fig.savefig(ROOT/'figures/cost_robustness.pdf',bbox_inches='tight');plt.close(fig)
print('Final results and inferential tables regenerated, 1540 rows.')
print(pd.DataFrame(tests).query("metric=='worst_1'")[['a','b','dataset','mean','lower','upper','holm']].to_string(index=False))
