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
# Learning efficiency: seed-level trapezoid using actual PPO steps, and interpolation to common env budget.
A=[];common=F.all_train_env_steps.min()
assert common==2599958272
for (m,s,ds),g in D.groupby(['method','seed','dataset']):
 g=g.sort_values('ppo_steps');x=g.ppo_steps.to_numpy();env=g.all_train_env_steps.to_numpy()
 assert np.all(np.diff(env)>0)
 a=dict(method=m,seed=s,dataset=ds)
 for k in ['success_rate','worst_1']:
  y=g[k].to_numpy();a['ppo_'+k]=np.trapezoid(y,x)/x[-1]
  xx=np.r_[env[env<common],common]; yy=np.interp(xx,env,y);a['env_'+k]=np.trapezoid(yy,xx)/common;a['at_env_'+k]=yy[-1]
 for thresh in [90,95,99]:
  hits=g[g.success_rate>=thresh];a['time_'+str(thresh)]=hits.ppo_steps.iloc[0]/1e6 if len(hits) else np.nan
 A.append(a)
A=pd.DataFrame(A);A.to_csv(ROOT/'data/seed_efficiency.csv',index=False)
for ds in ['sfl','tgs']:
 r=[]
 for m in M:
  g=A[(A.method==m)&(A.dataset==ds)]
  r.append([names[m]]+[pm(est(g[k])) for k in ['ppo_success_rate','ppo_worst_1','env_success_rate','at_env_success_rate']]+[f'{g.time_99.median():.0f} ({g.time_99.count()}/10)' if g.time_99.count() else '-- (0/10)'])
 save('efficiency_'+ds,r)
 r=[]
 for i,(a,b) in enumerate(contrasts):
  r.append([short[i]]+[interval(delta(a,b,k,ds,A)) for k in ['ppo_success_rate','ppo_worst_1','env_success_rate']])
 save('auc_'+ds,r)
# Compute table: primary elapsed standard/frozen groups, executed training incl confirmation.
r=[]
for m in M:
 g=F[(F.method==m)&(F.dataset==F.primary_dataset)]
 base=g[g.xla_mode=='standard'];f=g[g.xla_mode=='frozen']
 def rt(g): return f'{g.primary_elapsed_seconds.mean()/60:.1f} ({len(g)})' if len(g) else '--'
 r.append([names[m],f'{g.all_train_env_steps.mean()/1e9:.3f}',f'{g.confirmation_steps.mean()/1e9:.3f}',f'{g.all_train_env_steps.mean()/common:.2f}',rt(f),rt(base)])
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
def error(g,k):
 means=g.groupby('ppo_steps')[k].mean(); half=g.groupby('ppo_steps')[k].std()*t.ppf(.975,9)/np.sqrt(10)
 return means.index.to_numpy()/1e6,means.to_numpy(),half.to_numpy()
for label,ids in [('sfl_family',list(range(7))),('tgs_family',list(range(7,11)))]:
 fig,axs=plt.subplots(2,2,figsize=(7.2,5.0),sharex=True,layout='constrained')
 for j,ds in enumerate(['sfl','tgs']):
  for i,k in enumerate(['success_rate','worst_1']):
   ax=axs[i,j]
   for idx in ids:
    g=D[(D.method==M[idx])&(D.dataset==ds)];x,y,h=error(g,k); x,y,h=x[1:],y[1:],h[1:]
    ax.plot(x,y,color=colors[idx],marker=marks[idx],ms=3,lw=1.35,label=N[idx])
    if idx in [0,3,6,7,8,9,10]: ax.fill_between(x,y-h,y+h,color=colors[idx],alpha=.09,linewidth=0)
   ax.set_title(ds.upper()+'100k' if i==0 else '')
   ax.set_ylabel(['Mean success (%)','Worst 1% (%)'][i]);ax.grid(axis='y',alpha=.2)
   if i==1:ax.set_xlabel('PPO transitions (millions)')
   ax.set_xlim(48,302)
   if i==0:ax.set_ylim(78 if j==1 and label=='sfl_family' else 90,100.2)
   else:ax.set_ylim(0,101)
 handles,labels=axs[0,0].get_legend_handles_labels()
 fig.legend(handles,labels,loc='outside lower center',ncol=4 if len(ids)>4 else 2,frameon=False)
 fig.savefig(ROOT/'figures'/f'learning_{label}.pdf',bbox_inches='tight');plt.close(fig)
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
# Common-budget interpolated curves for the main comparisons (AUC computed per seed).
fig,axs=plt.subplots(1,2,figsize=(7.2,3.6),sharey=True,layout='constrained')
for ax,ds in zip(axs,['sfl','tgs']):
 for idx in [0,3,5,6,7,8,9,10]:
  g=D[(D.method==M[idx])&(D.dataset==ds)]
  x=np.linspace(0,common,120)
  y=np.array([np.interp(x,h.sort_values('all_train_env_steps').all_train_env_steps,h.sort_values('all_train_env_steps').success_rate) for _,h in g.groupby('seed')])
  ax.plot(x/1e9,y.mean(axis=0),color=colors[idx],lw=1.5,label=N[idx])
 ax.set_title(ds.upper()+'100k');ax.set_xlabel('Non-held-out transitions (billions)');ax.grid(alpha=.2)
axs[0].set_ylabel('Mean success (%)')
fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
fig.savefig(ROOT/'figures/common_budget.pdf',bbox_inches='tight');plt.close(fig)
print('Final results and inferential tables regenerated, 1540 rows.')
print(pd.DataFrame(tests).query("metric=='worst_1'")[['a','b','dataset','mean','lower','upper','holm']].to_string(index=False))
print(A[A.method.str.contains('current_l')].groupby(['method','dataset']).mean(numeric_only=True).to_string())
