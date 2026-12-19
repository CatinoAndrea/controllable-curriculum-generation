"""The two retained structural allocation methods, no additional variants."""
import random
import numpy as np
from ccg.generation.procedural.targets import actions

def prior():
    group=np.array([a['metric_id'] for a in actions()])
    return np.array([1/(5*np.count_nonzero(group==g)) for g in group])

class Teacher:
    def __init__(self,method,seed):
        if method not in ('two_stage','two_stage_consolidation','uniform'):raise ValueError(method)
        self.method=method;self.rng=random.Random(seed);self.shuffle_rng=random.Random(seed+1_000_003)
    def allocate(self,ids=None,successes=None):
        q=prior()
        if self.method=='uniform':
            return self.rng.choices(range(48),weights=q,k=2000),q.tolist()
        if ids is None:
            first=[i for i in range(48) for _ in range(5)];self.shuffle_rng.shuffle(first)
            return first,None
        ids=np.asarray(ids);wins=np.asarray(successes)
        if ids.shape!=(240,) or wins.shape!=(240,) or not np.all(np.bincount(ids,minlength=48)==5) or np.any((wins<0)|(wins>10)):raise ValueError("Expected 5 screens per target")
        util=np.bincount(ids,weights=wins*(10-wins)/100,minlength=48)/5
        w=q*util;probs=.85*w/w.sum()+.15*q if w.sum()>0 else q
        return self.rng.choices(range(48),weights=probs,k=1760),probs.tolist()
    def shuffle(self,n):
        ids=list(range(n));self.shuffle_rng.shuffle(ids);return ids

def refresh(teacher,generator,seen,screen,consolidate=None):
    generator.counts.clear()  # family round-robin restarts at each refresh
    # Finite structural support: unique within the current pool, never exclude
    # previously sampled training maps forever. Permanent held-out exclusion
    # remains immutable, including across both stages and resume.
    pool_seen=set(seen)
    ids,probs=teacher.allocate();rows,gen=generator.generate(ids,pool_seen)
    wins,steps=screen(rows,0);stats=[gen]
    if teacher.method!='uniform':
        second,probs=teacher.allocate(ids,wins)
        rest,gen=generator.generate(second,pool_seen)
        second_wins,extra=screen(rest,240)
        ids+=second;rows+=rest;wins=list(wins)+list(second_wins);steps+=extra;stats.append(gen)
        order=teacher.shuffle(2000)
        ids=[ids[i] for i in order];rows=[rows[i] for i in order];wins=[wins[i] for i in order]
    k=np.asarray(wins,dtype=np.int32)
    if k.shape!=(2000,) or np.any((k<0)|(k>10)):raise ValueError("Invalid screen counts")
    selected=np.argsort(-k*(10-k),kind='stable')[:256]
    replay_rows=[];extra={};rates=k[selected]/10
    if consolidate is not None:
        selected,replay_rows,rates,extra=consolidate(rows,k)
    ids_array=np.asarray(ids);util=k*(10-k)/100
    counts=np.bincount(ids_array,minlength=48)
    sums=np.bincount(ids_array,weights=util,minlength=48)
    chosen=[rows[i] for i in selected]
    if consolidate is not None:
        from ccg.core.levels import from_board
        chosen=[from_board(r) for r in chosen]+replay_rows
        assert len(chosen)==256
    return chosen,dict(target_mean_L=[float(sums[i]/counts[i]) if counts[i] else None for i in range(48)],frontier_fraction=float(np.mean((rates>=.4)&(rates<=.6))) if consolidate is not None else float(np.mean((k[selected]>=4)&(k[selected]<=6))),target_probabilities=probs,candidate_target_counts=np.bincount(ids,minlength=48).tolist(),
         selected_target_counts=np.bincount(np.asarray(ids)[selected],minlength=48).tolist(),mean_L=float(np.mean(rates*(1-rates))) if consolidate is not None else float(np.mean(k[selected]*(10-k[selected])/100)),
         screen_steps=steps,screen_requested_episodes=20000,generation=stats,**extra)
