"""FP32 LSTM with vectorized recurrent-weight gradient accumulation.
The forward recurrence is unchanged; BPTT uses one GEMM for dW over time/actors.
"""
import jax
import jax.numpy as jnp

def make_recurrent(unroll=4,precision='fp32'):
    dtype=jnp.float16 if precision=='fp16' else jnp.float32
    def dot(a,b):
        return jnp.dot(a.astype(dtype),b.astype(dtype),precision="tensorfloat32" if precision=="tf32" else None).astype(jnp.float32)
    def forward(h0,proj,dones,wh,bh):
        def step(carry,inp):
            v,done=inp
            c,h=jax.tree_util.tree_map(lambda z:jnp.where(done[:,None],jnp.zeros_like(z),z),carry)
            i,f,g,o=jnp.split(dot(h,wh)+bh+v,4,-1)
            i=jax.nn.sigmoid(i);f=jax.nn.sigmoid(f);g=jnp.tanh(g);o=jax.nn.sigmoid(o)
            cn=f*c+i*g;hn=o*jnp.tanh(cn)
            return (cn,hn),(hn,c,h,i,f,g,o,cn)
        h,ys=jax.lax.scan(step,h0,(proj,dones),unroll=unroll)
        return (h,ys[0]),(ys[1:],dones,wh)
    @jax.custom_vjp
    def recurrent(h0,proj,dones,wh,bh):
        return forward(h0,proj,dones,wh,bh)[0]
    def backward(res,gout):
        (cs,hs,ins,fs,gs,os,cns),dones,wh=res
        (dc,dh),dys=gout
        def step(carry,inp):
            dc,dh=carry;c,h,i,f,g,o,cn,done,dy=inp
            dh=dh+dy
            tc=jnp.tanh(cn)
            dc=dc+dh*o*(1-tc*tc)
            di=dc*g*i*(1-i);df=dc*c*f*(1-f);dg=dc*i*(1-g*g);do=dh*tc*o*(1-o)
            gate=jnp.concatenate((di,df,dg,do),-1)
            prevh=dot(gate,wh.T)
            prevc=dc*f
            return (jnp.where(done[:,None],0.,prevc),jnp.where(done[:,None],0.,prevh)),gate
        hgrad,gate=jax.lax.scan(step,(dc,dh),(cs,hs,ins,fs,gs,os,cns,dones,dys),reverse=True,unroll=unroll)
        wgrad=dot(hs.reshape((-1,hs.shape[-1])).T,gate.reshape((-1,gate.shape[-1])))
        return hgrad,gate,None,wgrad,jnp.sum(gate,axis=(0,1))
    recurrent.defvjp(forward,backward)
    return recurrent
