"""One reproducible dataset generator: SFL-solvable or balanced structural TGS."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from ccg.core.levels import from_board,solvable,topology,FIELDS
from ccg.generation.procedural.targets import actions

def sfl(count,seed):
    import jax
    from jaxued.environments.maze import make_level_generator
    from ccg.core.levels import unpack
    gen=jax.jit(jax.vmap(make_level_generator(13,13,60)))
    key=jax.random.PRNGKey(seed);rows=[]
    while len(rows)<count:
        key,k=jax.random.split(key)
        for row in unpack(gen(jax.random.split(k,1024))):
            if solvable(row):
                rows.append(row)
                if len(rows)==count:break
    return rows,np.full(count,-1,np.int16),np.full(count,'random',dtype='U32')

def tgs(count,seed,workers):
    from ccg.generation.procedural.generator import Generator
    if count<85 or count%5:raise ValueError("TGS dataset requires equal group quotas, at least 85 levels")
    catalog=actions();seen=set();rows=[];ids=[];families=[]
    with Generator(seed,workers) as gen:
        # Exact integer quotas: equal groups, then targets, then compatible families.
        plan=[]
        for group in range(5):
            targets=[a for a in catalog if a['metric_id']==group]
            q,r=divmod(count//5,len(targets))
            for i,a in enumerate(targets):
                n=q+(i<r);fs=a['compatible_generators'];fq,fr=divmod(n,len(fs))
                for j,f in enumerate(fs):
                    if fq+(j<fr):plan.append((a,f,fq+(j<fr)))
        plan.sort(key=lambda t:(0 if t[0]['metric']=='shortest_path' else 1,-t[0]['target'] if t[0]['metric']=='shortest_path' else t[0]['id']))
        for a,f,n in plan:
            for start in range(0,n,2000):
                k=min(2000,n-start)
                batch,_=gen.generate([a['id']]*k,seen,[f]*k)
                rows.extend(from_board(r) for r in batch);ids.extend([a['id']]*k);families.extend([f]*k)
    order=np.random.default_rng(seed+999).permutation(count)
    return [rows[int(i)] for i in order],np.asarray(ids,np.int16)[order],np.asarray(families,dtype='U32')[order]

PREFABS=('SixteenRooms','SixteenRooms2','Labyrinth','LabyrinthFlipped','Labyrinth2','StandardMaze','StandardMaze2','StandardMaze3')

def prefabs():
    """The eight canonical 13x13 JaxUED prefabs, not the larger DCD suite."""
    from jaxued.environments.maze import Level
    from ccg.core.levels import unpack
    rows=unpack(Level.load_prefabs(PREFABS))
    if len(rows)!=8 or not all(solvable(r) for r in rows):raise ValueError('Invalid canonical prefab set')
    return rows,np.arange(8,dtype=np.int16),np.asarray(PREFABS,dtype='U32')

def save(output,distribution,seed,rows,ids,families):
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    arrays={k:np.asarray([r[k] for r in rows]) for k in FIELDS}
    file=output/'levels.npz'
    np.savez_compressed(file,**arrays,action_id=ids,generator_family=families)
    info=dict(distribution=distribution,count=len(rows),seed=seed,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
              dimensions=[13,13],solvable=True,topology_unique=len({topology(r) for r in rows})==len(rows))
    (output/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    return info

def load(directory):
    directory=Path(directory);meta=json.loads((directory/'manifest.json').read_text());file=directory/'levels.npz'
    if hashlib.sha256(file.read_bytes()).hexdigest()!=meta['sha256']:raise ValueError("Dataset hash mismatch")
    with np.load(file,allow_pickle=False) as z:
        arrays={k:z[k] for k in FIELDS}
        rows=[{k:arrays[k][i].tolist() for k in FIELDS} for i in range(meta['count'])]
        ids=z['action_id'].copy()
    return rows,ids,meta

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--distribution',choices=('sfl','tgs','jaxued8'),required=True)
    p.add_argument('--count',type=int,default=100000);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.count<1 or not 0<=a.seed<2**32:raise ValueError("Invalid count/seed")
    if a.distribution=='sfl':
        from ccg.core.determinism import configure
        configure();rows,ids,families=sfl(a.count,a.seed)
    elif a.distribution=='tgs':rows,ids,families=tgs(a.count,a.seed,a.workers)
    else:
        if a.count!=8:raise ValueError('JaxUED prefab set has exactly eight levels; use --count 8')
        from ccg.core.determinism import configure
        configure();rows,ids,families=prefabs()
    print(json.dumps(save(a.output,a.distribution,a.seed,rows,ids,families),indent=2))
if __name__=='__main__':main()
