"""Small backend smoke test; no full experiment or permanent artifacts."""
from ued.core.determinism import configure
configure()
import jax
import jax.numpy as jnp
import numpy as np
from ued.core.ppo import setup
from ued.core.levels import pack,unpack
from ued.core.rollouts import EpisodeScorer,make_sfl_scorer
from jaxued.environments.maze import make_level_generator
ts,block=setup(0,4577,0.)
rows=unpack(jax.vmap(make_level_generator(13,13,60))(jax.random.split(jax.random.PRNGKey(1),2)))
scorer=EpisodeScorer(100)
wins,steps=scorer.score(ts.params,[(r,i,10) for i,r in enumerate(rows)],1,20,0)
assert len(wins)==2 and all(0<=x<=10 for x in wins)
p=make_sfl_scorer(2,250)(ts.params,jax.random.PRNGKey(2),pack(rows))
assert np.isfinite(np.asarray(p)).all()
for tgs,n in [(False,1000),(True,256)]:
    tree=pack([rows[i%2] for i in range(n)])
    shape=jax.eval_shape(lambda s,k,l:block(s,k,l,length=1,tgs=tgs),ts,jax.random.PRNGKey(3),tree)
    assert shape[1]['loss'].shape==(1,)
print('BACKEND_SMOKE_PASS',wins,np.asarray(p).tolist(),flush=True)
