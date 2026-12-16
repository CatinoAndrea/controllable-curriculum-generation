"""Canonical level representation, independent of method and backend."""
import hashlib,json
import numpy as np
FIELDS=('wall_map','agent_pos','goal_pos','agent_dir','width','height')

def identity(row):
    return hashlib.sha256(json.dumps({k:row[k] for k in FIELDS},sort_keys=True,separators=(',',':')).encode()).hexdigest()

def topology(row):
    return hashlib.sha256(np.asarray(row['wall_map'],dtype=np.uint8).tobytes()).hexdigest()

def from_board(row):
    b=np.asarray(row['board']);s=np.argwhere(b==3);g=np.argwhere(b==4)
    if b.shape!=(13,13) or s.shape!=(1,2) or g.shape!=(1,2):raise ValueError("Invalid board")
    return dict(wall_map=(b==2).tolist(),agent_pos=s[0,::-1].tolist(),goal_pos=g[0,::-1].tolist(),agent_dir=int(row['agent_dir']),width=13,height=13)

def pack(rows):
    import jax.numpy as jnp
    from jaxued.environments.maze import Level
    return Level(**{k:jnp.asarray([r[k] for r in rows],dtype=d) for k,d in zip(FIELDS,(jnp.bool_,jnp.uint32,jnp.uint32,jnp.uint8,jnp.int32,jnp.int32))})

def unpack(levels):
    fields={k:np.asarray(getattr(levels,k)) for k in FIELDS}
    return [{k:v[i].tolist() for k,v in fields.items()} for i in range(len(fields['agent_dir']))]

def solvable(row):
    from ued.generation.bitboard import wall_bits,reachable
    a,b=row['agent_pos'];x,y=row['goal_pos']
    if not all(0<=v<13 for v in (a,b,x,y)):return False
    return reachable(wall_bits(row['wall_map']),1<<(b*13+a),1<<(y*13+x))
