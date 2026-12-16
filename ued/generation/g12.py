"""Two-stage persistent G12 editing; batch independent source searches by stage."""
import numpy as np
from ued.core.levels import identity
from ued.core.utility import unbiased_learnability
from .search import descendants_iter
from collections import Counter

def mutate(rows,p,seed,cycle,screen,confirm):
    p=np.asarray(p,dtype=np.float32)
    if len(rows)!=1000 or len(p)!=1000:raise ValueError("G12 expects 1000 SFL positions")
    L=p*(1-p)
    eligible=[int(i) for i in np.flatnonzero(np.isfinite(p)&((p<np.float32(.4))|(p>np.float32(.6))))]
    eligible.sort(key=lambda i:(-L[i],i))
    def factory(i):
        def rng(stage,h):
            return np.random.default_rng(np.random.SeedSequence([seed,81003,cycle,i,stage]+[int(h[j:j+8],16) for j in range(0,64,8)]))
        return rng
    gens={i:descendants_iter(rows[i],factory(i)) for i in eligible}
    pending={};results={};screen_steps=0;screen_episodes=0
    def advance(i,value=None,initial=False):
        try:pending[i]=next(gens[i]) if initial else gens[i].send(value)
        except StopIteration as e:results[i]=e.value
    for i in eligible:advance(i,initial=True)
    while pending:
        batch=list(pending.items());pending.clear()
        req=[(r,i*32+node,n) for i,items in batch for r,node,n in items]
        wins,steps=screen(req);screen_steps+=steps;screen_episodes+=sum(n for _,_,n in req)
        offset=0
        for i,items in batch:
            advance(i,[dict(n=n,successes=int(w)) for (_,_,n),w in zip(items,wins[offset:offset+len(items)],strict=True)])
            offset+=len(items)
        assert offset==len(wins)
    final=list(rows);changed=[]
    for i in eligible:
        result=results[i]
        if result['reason'] is None:
            final[i]=result['replacement']
            if identity(final[i])!=identity(rows[i]):changed.append(i)
    # Selection is finished. Independent confirmation is purely descriptive.
    req=[(r,i*2+role,100) for i in changed for role,r in enumerate((rows[i],final[i]))]
    wins,confirmation_steps=confirm(req)
    gains=[];before=[];after=[];frontier=0;depth={6:[],12:[]}
    for j,i in enumerate(changed):
        a,b=map(int,wins[2*j:2*j+2])
        l0,l1=map(float,unbiased_learnability([a,b],100))
        gain=l1-l0;before.append(l0);after.append(l1);gains.append(gain)
        frontier+=int(40<=b<=60)-int(40<=a<=60)
        result=results[i];depth[result['nodes'][result['winner']]['depth']].append(gain)
    mean=lambda x:float(np.mean(x)) if x else None
    stats=dict(eligible=len(eligible),changed=len(changed),delta_mean_L=sum(gains)/1000,
               changed_mean_L_before=mean(before),changed_mean_L_after=mean(after),
               changed_mean_delta=mean(gains),improved=sum(g>1e-12 for g in gains),
               worse=sum(g< -1e-12 for g in gains),tied=sum(abs(g)<=1e-12 for g in gains),
               delta_frontier_fraction=frontier/1000,
               depth={str(k):dict(count=len(v),mean_delta=mean(v)) for k,v in depth.items()},
               screen_steps=screen_steps,confirmation_steps=confirmation_steps,screen_requested_episodes=screen_episodes,confirmation_requested_episodes=200*len(changed))
    return final,stats,results
