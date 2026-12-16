"""Projected recurrent PPO model, parameter tree and FP32 master weights retained."""
import jax
import jax.numpy as jnp
import distrax
from .model import ActorCritic

class TunedActorCritic:
    initialize_carry=staticmethod(ActorCritic.initialize_carry)
    def __init__(self,precision='fp32',rnn_unroll=1,fused=False,custom=False):
        self.precision=precision;self.rnn_unroll=rnn_unroll;self.fused=fused;self.custom=custom
        if custom:
            from .recurrent import make_recurrent
            self.recurrent=make_recurrent(rnn_unroll,precision)
    def apply(self,variables,inputs,hidden):
        p=variables['params'];obs,dones=inputs
        def dot(a,b):
            if self.precision in ('fp16','bf16'):
                dtype=jnp.float16 if self.precision=='fp16' else jnp.bfloat16
                return jnp.dot(a.astype(dtype),b.astype(dtype)).astype(jnp.float32)
            return jnp.dot(a,b,precision="tensorfloat32" if self.precision=="tf32" else None)
        x=obs.image;shape=x.shape[:-3]
        x=jax.lax.conv_general_dilated(x.reshape((-1,*x.shape[-3:])),p['Conv_0']['kernel'],(1,1),'VALID',dimension_numbers=('NHWC','HWIO','NHWC'))
        x=jax.nn.relu(x+p['Conv_0']['bias']).reshape((*shape,-1))
        d=dot(jax.nn.one_hot(obs.agent_dir,4),p['scalar_embed']['kernel'])+p['scalar_embed']['bias']
        x=jnp.concatenate((x,d),-1)
        w=p['OptimizedLSTMCell_0'];gates=('i','f','g','o')
        wi=jnp.concatenate([w['i'+k]['kernel'] for k in gates],-1)
        wh=jnp.concatenate([w['h'+k]['kernel'] for k in gates],-1)
        bh=jnp.concatenate([w['h'+k]['bias'] for k in gates],-1)
        if self.fused and x.shape[0]==1:
            kernel=jnp.concatenate((wi,wh),axis=0)
            c,h=jax.tree_util.tree_map(lambda z:jnp.where(dones[0,:,None],jnp.zeros_like(z),z),hidden)
            i,f,g,o=jnp.split(dot(jnp.concatenate((x[0],h),-1),kernel)+bh,4,-1)
            c=jax.nn.sigmoid(f)*c+jax.nn.sigmoid(i)*jnp.tanh(g)
            h=jax.nn.sigmoid(o)*jnp.tanh(c);hidden=(c,h);x=h[None]
        else:
            proj=dot(x,wi)
            def step(carry,inp):
                v,done=inp
                c,h=jax.tree_util.tree_map(lambda z:jnp.where(done[:,None],jnp.zeros_like(z),z),carry)
                i,f,g,o=jnp.split(dot(h,wh)+bh+v,4,-1)
                c=jax.nn.sigmoid(f)*c+jax.nn.sigmoid(i)*jnp.tanh(g)
                h=jax.nn.sigmoid(o)*jnp.tanh(c)
                return (c,h),h
            if self.custom: hidden,x=self.recurrent(hidden,proj,dones,wh,bh)
            else: hidden,x=jax.lax.scan(step,hidden,(proj,dones),unroll=self.rnn_unroll)
        def dense(x,name):return dot(x,p[name]['kernel'])+p[name]['bias']
        logits=dense(jax.nn.relu(dense(x,'actor0')),'actor1')
        value=dense(jax.nn.relu(dense(x,'critic0')),'critic1').squeeze(-1)
        return hidden,distrax.Categorical(logits=logits),value
