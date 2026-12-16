"""Generate fresh examples for all 48 targets, verify actual geometry and dataset round trip."""
from pathlib import Path
import tempfile
import numpy as np
from ccg.generation.procedural.generator import Generator
from ccg.generation.procedural.targets import actions
from ccg.generation.procedural.metrics import matches,connected_components_and_metrics,bfs
from ccg.core.levels import from_board,solvable,topology
from ccg.evaluation.datasets import save,load,tgs
catalog=actions()
with Generator(2026,1) as gen:
    rows,stats=gen.generate(range(48),set())
assert len(rows)==len({r['topology_sha256'] for r in rows})==48
for r,a in zip(rows,catalog,strict=True):
    b=r['board'];m=connected_components_and_metrics(b)
    s=tuple(np.argwhere(np.asarray(b)==3)[0]);g=tuple(np.argwhere(np.asarray(b)==4)[0])
    actual=dict(shortest_path=bfs(b,s)[g],cycles=m['cycles'],dead_ends=m['dead'],junctions=m['degree3'],wall_density=m['wall_density'])
    assert actual==r['actual'] and matches(dict(actual=actual),a)
    assert solvable(from_board(r))
print('GENERATOR_48_TARGETS_PASS',stats,flush=True)
rows,ids,families=tgs(85,20261129,1)
assert len(rows)==len({topology(r) for r in rows})==85
groups=np.array([catalog[int(i)]['metric_id'] for i in ids])
assert np.bincount(groups).tolist()==[17]*5 and len(set(ids))==48
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'data';save(p,'tgs',20261129,rows,ids,families);other,actual,meta=load(p)
    assert rows==other and np.array_equal(ids,actual) and meta['count']==85
print('BALANCED_DATASET_PASS',len(rows),flush=True)
