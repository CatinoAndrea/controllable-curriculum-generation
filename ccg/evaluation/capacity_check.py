"""Stress the tightest ribbon target against the frozen evaluation exclusion set."""
from pathlib import Path
from ccg.evaluation.datasets import load
from ccg.core.levels import topology
from ccg.generation.procedural.targets import actions
from ccg.generation.procedural.generator import Generator

def check(dataset):
    rows,_,meta=load(dataset)
    forbidden={topology(r) for r in rows}
    target=next(a['id'] for a in actions() if a['metric']=='shortest_path' and a['target']==88)
    # Even if the exploitation distribution is concentrated on this target,
    # 1,760 exploitation candidates plus 5 exploratory candidates must fit.
    counts=[];last=set()
    with Generator(99088,4) as gen:
        for i in range(2):
            used=set(forbidden)
            batch,stats=gen.generate([target]*1765,used)
            h={r['topology_sha256'] for r in batch}
            assert len(h)==1765 and not h&forbidden
            counts.append(dict(pool=i,count=len(h),overlap_previous=len(h&last),**stats));last=h
            print('CAPACITY_POOL_PASS',i,counts[-1],flush=True)
    return dict(target=88,heldout_sha256=meta['sha256'],pools=counts,passed=True)
