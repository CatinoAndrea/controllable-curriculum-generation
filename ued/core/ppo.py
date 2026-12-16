"""Shared recurrent PPO. The curriculum controls actor allocation, not PPO math."""
from functools import partial
from typing import NamedTuple
import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState
from jaxued.environments import Maze
from jaxued.environments.maze import make_level_generator
from jaxued.wrappers import AutoReplayWrapper
from .model import ActorCritic
from .network import TunedActorCritic

class Transition(NamedTuple):
    terminal: object
    previous_done: object
    action: object
    value: object
    reward: object
    log_prob: object
    obs: object

def setup(seed,updates,entropy):
    env=AutoReplayWrapper(Maze(max_height=13,max_width=13,agent_view_size=5,normalize_obs=True))
    net=ActorCritic(7)
    key,ik=jax.random.split(jax.random.PRNGKey(seed))
    level=make_level_generator(13,13,60)(key)
    obs,_=env.reset_to_level(key,level,env.default_params)
    obs=jax.tree_util.tree_map(lambda x:jnp.broadcast_to(x,(1,1)+x.shape),obs)
    params=net.init(ik,(obs,jnp.zeros((1,1),bool)),net.initialize_carry((1,)))
    schedule=lambda count:2.5e-4*(1-count//16/updates)
    tx=optax.chain(optax.clip_by_global_norm(.5),optax.adam(schedule,eps=1e-5))
    state=TrainState.create(apply_fn=net.apply,params=params,tx=tx)
    return state,make_block(env,entropy)

def make_block(env,entropy):
    network=TunedActorCritic('fp32',4,True,True)
    generate=make_level_generator(13,13,60)
    @partial(jax.jit,static_argnames=('length','tgs'))
    def block(state,key,curriculum,length,tgs=False):
        def update(carry,_):
            ts,key=carry
            key,lk,rk=jax.random.split(key,3)
            if tgs:
                ids=jax.random.permutation(lk,256)
                levels=jax.tree_util.tree_map(lambda x:x[ids],curriculum)
            else:
                lk,sk=jax.random.split(lk)
                fresh=jax.vmap(generate)(jax.random.split(lk,128))
                ids=jax.random.randint(sk,(128,),0,len(curriculum.agent_dir))
                levels=jax.tree_util.tree_map(lambda x,y:jnp.concatenate((x,y[ids]),0),fresh,curriculum)
            obs,s=jax.vmap(env.reset_to_level,in_axes=(0,0,None))(jax.random.split(rk,256),levels,env.default_params)
            h=network.initialize_carry((256,));d=jnp.zeros(256,bool)
            def step(c,_):
                key,s,obs,d,h=c
                key,ak,ek=jax.random.split(key,3)
                h,pi,v=network.apply(ts.params,(jax.tree_util.tree_map(lambda x:x[None],obs),d[None]),h)
                a=pi.sample(seed=ak).squeeze(0)
                o,ns,r,nd,_=jax.vmap(env.step,in_axes=(0,0,0,None))(jax.random.split(ek,256),s,a,env.default_params)
                return (key,ns,o,nd,h),Transition(nd,d,a,v.squeeze(0),r,pi.log_prob(a).squeeze(0),obs)
            (key,s,obs,d,h),traj=jax.lax.scan(step,(key,s,obs,d,h),None,length=256)
            _,_,last=network.apply(ts.params,(jax.tree_util.tree_map(lambda x:x[None],obs),d[None]),h)
            last=last.squeeze(0)
            def gae(c,t):
                g,v=c;cont=1-t.terminal
                delta=t.reward+.99*v*cont-t.value;g=delta+.99*.95*cont*g
                return (g,t.value),g
            _,adv=jax.lax.scan(gae,(jnp.zeros_like(last),last),traj,reverse=True,unroll=16)
            targets=adv+traj.value
            def epoch(c,_):
                ts,key=c;key,pk=jax.random.split(key)
                ids=jax.random.permutation(pk,256).reshape(4,64)
                def minibatch(ts,idx):
                    t=jax.tree_util.tree_map(lambda x:x[:,idx],traj);a=adv[:,idx];target=targets[:,idx]
                    h0=network.initialize_carry((64,))
                    def loss(params):
                        _,pi,v=network.apply(params,(t.obs,t.previous_done),h0)
                        ratio=jnp.exp(pi.log_prob(t.action)-t.log_prob)
                        norm=(a-a.mean())/(a.std()+1e-8)
                        actor=-jnp.minimum(ratio*norm,jnp.clip(ratio,.96,1.04)*norm).mean()
                        clipped=t.value+jnp.clip(v-t.value,-.04,.04)
                        critic=.5*jnp.maximum((v-target)**2,(clipped-target)**2).mean()
                        ent=pi.entropy().mean()
                        return actor+.5*critic-entropy*ent,(actor,critic,ent)
                    (loss_value,aux),grad=jax.value_and_grad(loss,has_aux=True)(ts.params)
                    return ts.apply_gradients(grads=grad),(loss_value,*aux)
                ts,metrics=jax.lax.scan(minibatch,ts,ids)
                return (ts,key),metrics
            (ts,key),metrics=jax.lax.scan(epoch,(ts,key),None,length=4)
            loss,actor,critic,ent=(x.mean() for x in metrics)
            return (ts,key),dict(loss=loss,actor=actor,critic=critic,entropy=ent,mean_step_reward=traj.reward.mean())
        return jax.lax.scan(update,(state,key),None,length=length)
    return block
