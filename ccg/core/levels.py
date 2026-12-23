"""Canonical level representation, independent of method and backend."""
import hashlib,json
import numpy as np
FIELDS=('wall_map','agent_pos','goal_pos','agent_dir','width','height')

# Reserved wall layouts excluded from every structural training pool.
# These fingerprints identify the eight canonical 13x13 layouts in the
# bundled environment's upstream JaxUED revision (see vendor/jaxued/README.md).
RESERVED_TOPOLOGIES = frozenset((
    '64dfd106a46889628a736c76b6a5e0906d2f82a25d7a3d7387d87cafe8c44464',
    '1a7dd1e3d01ce547755a3612d408e9c0fff5d79d4357d49c3ef1c09cab04ea97',
    'd2d7e5e3691ed06c5bcaa5ad2141c23b4e1ab9439a498f891903f849aa81dc3f',
    '0a7c8f2252c8d33ba5fa9b67186ffbf854795436203b86d56da8c04d77d482a1',
    'f4a90856bdf15f638a4aa6fae80a134ac93552afeb3c20f5d5a2ed1b41ee55b9',
    '284cb5d9195db6fb5a54b47419f9c00010eb930af4ff6f33dee97f43d242c33f',
    'ff69826ae13f081bd3b0c3a7486b70ab6808f18d7d73a6f28abcd76dfc45fbf3',
    '849943bcad88817c938a1b858388dd85036af886bb45bccdd37f84620c27db72',
))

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
    from ccg.generation.bitboard import wall_bits,reachable
    a,b=row['agent_pos'];x,y=row['goal_pos']
    if not all(0<=v<13 for v in (a,b,x,y)):return False
    return reachable(wall_bits(row['wall_map']),1<<(b*13+a),1<<(y*13+x))
