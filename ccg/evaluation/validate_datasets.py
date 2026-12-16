"""Verify actual held-out geometry, quotas, fingerprints and solvability."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from ccg.core.levels import FIELDS,topology
from ccg.evaluation.datasets import load,PREFABS
from ccg.generation.procedural.targets import actions
from ccg.generation.procedural.metrics import walk,metric_kernel

def validate(path):
    rows,ids,meta=load(path)
    if len(rows)!=meta['count'] or len(ids)!=len(rows):raise ValueError('Dataset cardinality')
    with np.load(Path(path)/'levels.npz',allow_pickle=False) as z:
        families=z['generator_family'].tolist()
    catalog=actions();counts=Counter();groups=Counter();seen=set()
    for i,r in enumerate(rows):
        wall=np.asarray(r['wall_map'],dtype=bool)
        x,y=r['agent_pos'];gx,gy=r['goal_pos']
        if wall.shape!=(13,13) or r['width']!=13 or r['height']!=13 or not 0<=r['agent_dir']<4 or not all(0<=v<13 for v in (x,y,gx,gy)):
            raise ValueError(f'Bad level format {i}')
        if (x,y)==(gx,gy) or wall[y,x] or wall[gy,gx]:raise ValueError(f'Invalid endpoints {i}')
        free=(~wall).reshape(169);_,d,_=walk(free,13*y+x)
        if d[13*gy+gx]<0:raise ValueError(f'Unsolvable level {i}')
        h=topology(r)
        if meta['topology_unique'] and h in seen:raise ValueError(f'Duplicate topology {i}')
        seen.add(h)
        if meta['distribution']=='tgs':
            action=catalog[int(ids[i])]
            if families[i] not in action['compatible_generators']:raise ValueError(f'Family mismatch {i}')
            _,dead,_,cycles,walls,junctions=metric_kernel(free)
            actual=dict(shortest_path=int(d[13*gy+gx]),dead_ends=int(dead),cycles=int(cycles),junctions=int(junctions),wall_density=walls/169)[action['metric']]
            if abs(actual-action['target'])>(.5/169+1e-10 if action['metric']=='wall_density' else 0):
                raise ValueError(f'Target mismatch {i}: {action} actual={actual}')
            counts[int(ids[i])]+=1;groups[action['metric_id']]+=1
    if meta['distribution']=='tgs':
        if len(seen)!=len(rows):raise ValueError('TGS topology uniqueness')
        if len(counts)!=48 or len(groups)!=5 or set(groups.values())!={len(rows)//5}:raise ValueError('TGS group quotas')
        for g in range(5):
            n=[counts[a['id']] for a in catalog if a['metric_id']==g]
            if max(n)-min(n)>1:raise ValueError('TGS target quotas')
    if meta['distribution']=='jaxued8' and (families!=list(PREFABS) or ids.tolist()!=list(range(8))):raise ValueError('Prefab identity')
    return dict(**meta,validated=len(rows),unique_topologies=len(seen),target_counts=dict(counts),group_counts=dict(groups))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('datasets',nargs='+',type=Path);a=p.parse_args()
    for path in a.datasets:print(json.dumps(validate(path),sort_keys=True),flush=True)
if __name__=='__main__':main()
