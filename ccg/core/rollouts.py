"""One fixed-budget SFL scorer and batched independent-episode encoder kernel."""
from functools import partial
import jax
import jax.numpy as jnp
import numpy as np
import distrax
from jaxued.environments import Maze
from jaxued.environments.maze import make_level_generator
from jaxued.wrappers import AutoReplayWrapper
from .model import ActorCritic
from .levels import pack,unpack,identity

def make_sfl_scorer(batch=5000,steps=2000):
    """First ten completed episodes inside a fixed 2000-step rollout.
    Use the historical trace reduction rather than the unvalidated streaming variant.
    """
    env=AutoReplayWrapper(Maze(max_height=13,max_width=13,agent_view_size=5,normalize_obs=True))
    net=ActorCritic(7)
    @jax.jit
    def score(params,key,levels):
        key,rk=jax.random.split(key)
        obs,state=jax.vmap(env.reset_to_level,in_axes=(0,0,None))(jax.random.split(rk,batch),levels,env.default_params)
        h=ActorCritic.initialize_carry((batch,))
        def step(c,_):
            s,o,d,h,rng=c
            rng,ak=jax.random.split(rng)
            h,pi,_=net.apply(params,(jax.tree_util.tree_map(lambda x:x[None],o),d[None]),h)
            action=pi.sample(seed=ak).squeeze(0)
            rng,ek=jax.random.split(rng)
            o,s,r,d,_=jax.vmap(env.step,in_axes=(0,0,0,None))(jax.random.split(ek,batch),s,action,env.default_params)
            return (s,o,d,h,rng),(d,r)
        _,(dones,rewards)=jax.lax.scan(step,(state,obs,jnp.zeros(batch,bool),h,key),None,length=steps)
        def outcome(d,r):
            ends=jnp.argwhere(d,size=10,fill_value=steps).squeeze()
            starts=jnp.concatenate((jnp.array([-1]),ends[:-1]))
            ix=jnp.arange(steps)
            wins=jax.vmap(lambda s,e:jnp.sum((r>0)*1.0*((ix>s)&(ix<=e)&(e!=steps))))(starts,ends)
            return wins.mean(where=ends!=steps)
        return jax.vmap(outcome,in_axes=(1,1))(dones,rewards)
    return score

class SFLScorer:
    def __init__(self):
        self.scorers={}
        self.generate=jax.jit(jax.vmap(make_level_generator(13,13,60)))
    def score(self,params,key,levels):
        n=len(levels.agent_dir)
        if n not in self.scorers:self.scorers[n]=make_sfl_scorer(n)
        return self.scorers[n](params,key,levels)
    def fresh(self,params,key):
        ls=[];ps=[]
        for k in jax.random.split(key,5):
            k,lk=jax.random.split(k)
            levels=self.generate(jax.random.split(lk,5000))
            ps.append(np.asarray(self.score(params,k,levels)));ls.extend(unpack(levels))
        return ls,np.concatenate(ps),50000000
    def replay(self,params,key,rows):
        p=np.asarray(self.score(params,key,pack(rows)))
        return p,2000*len(rows)

@partial(jax.jit,static_argnums=(2,))
def derive_keys(seed,words,episodes):
    def one(row):
        key=jax.random.PRNGKey(seed)
        for i in range(words.shape[1]):key=jax.random.fold_in(key,row[i])
        return jax.vmap(lambda i:jax.random.fold_in(key,i))(jnp.arange(episodes,dtype=jnp.uint32))
    return jax.vmap(one)(words)

def make_encoder(episodes):
    """FP32 G12 encoder lookup, with independent per-episode keys.
    Cached observations for 676 pose/orientation pairs; first-terminal success only.
    """
    maze=Maze(max_height=13,max_width=13,agent_view_size=5,normalize_obs=True)
    @jax.jit
    def evaluate(params,keys,levels):
        m=keys.shape[0];n=m*episodes
        keys=keys.reshape(n,2)
        repeated=jax.tree_util.tree_map(lambda x:jnp.repeat(x,episodes,axis=0),levels)
        split=jax.vmap(lambda k:jax.random.split(k,2))(keys)
        keys=split[:,0]
        _,start=jax.vmap(maze.reset_to_level,in_axes=(0,0,None))(split[:,1],repeated,maze.default_params)
        _,maps=jax.vmap(maze.reset_to_level,in_axes=(0,0,None))(split[::episodes,1],levels,maze.default_params)
        p=params['params'];w=p['OptimizedLSTMCell_0'];gates=('i','f','g','o')
        wi=jnp.concatenate([w['i'+g]['kernel'] for g in gates],-1)
        wh=jnp.concatenate([w['h'+g]['kernel'] for g in gates],-1)
        bh=jnp.concatenate([w['h'+g]['bias'] for g in gates],-1)
        def table_for(s):
            def view(i):
                pos=jnp.array([(i//4)%13,i//52],dtype=jnp.uint32)
                return maze.get_obs(s.replace(agent_pos=pos,agent_dir=(i%4).astype(jnp.uint8)))
            return jax.vmap(view)(jnp.arange(676,dtype=jnp.int32))
        views=jax.vmap(table_for)(maps)
        x=views.image.reshape((-1,*views.image.shape[-3:]))
        x=jax.nn.relu(jax.lax.conv_general_dilated(x,p['Conv_0']['kernel'],(1,1),'VALID',dimension_numbers=('NHWC','HWIO','NHWC'))+p['Conv_0']['bias']).reshape((m,676,-1))
        d=jnp.dot(jax.nn.one_hot(views.agent_dir,4),p['scalar_embed']['kernel'])+p['scalar_embed']['bias']
        table=jnp.dot(jnp.concatenate((x,d),-1),wi)
        h=ActorCritic.initialize_carry((n,));z=jnp.zeros(n,bool)
        def step(c,_):
            state,h,done,alive,wins,keys=c
            split=jax.vmap(lambda k:jax.random.split(k,3))(keys)
            keys,ak,ek=split[:,0],split[:,1],split[:,2]
            pos=state.agent_pos;dr=state.agent_dir
            proj=table[jnp.arange(n)//episodes,(pos[:,1]*13+pos[:,0])*4+dr]
            cc,hh=jax.tree_util.tree_map(lambda x:jnp.where(done[:,None],0.,x),h)
            i,f,g,o=jnp.split(jnp.dot(hh,wh)+bh+proj,4,-1)
            cc=jax.nn.sigmoid(f)*cc+jax.nn.sigmoid(i)*jnp.tanh(g)
            hh=jax.nn.sigmoid(o)*jnp.tanh(cc)
            logits=jnp.dot(jax.nn.relu(jnp.dot(hh,p['actor0']['kernel'])+p['actor0']['bias']),p['actor1']['kernel'])+p['actor1']['bias']
            acts=jax.vmap(lambda l,k:distrax.Categorical(logits=l[None,None]).sample(seed=k).reshape(()))(logits,ak)
            def advance(k,s,a):
                _,k=jax.random.split(k)
                st,r=maze._step_agent(k,s,a,maze.default_params)
                st=st.replace(time=st.time+1)
                done=maze.is_terminal(st,maze.default_params)
                return st.replace(terminal=done),r,done
            state,reward,done=jax.vmap(advance)(ek,state,acts)
            wins=wins|(alive&(reward>0));alive=alive&~done
            # Keep reset semantics identical while collecting only first-episode outcomes.
            state=jax.tree_util.tree_map(lambda x,y:jax.vmap(jax.lax.select)(done,x,y),start,state)
            return (state,(cc,hh),done,alive,wins,keys),None
        out,_=jax.lax.scan(step,(start,h,z,~z,z,keys),None,length=250)
        return out[4].reshape((m,episodes)),(~out[3]).reshape((m,episodes))
    return evaluate

class EpisodeScorer:
    def __init__(self,actor_batch=2560):
        if actor_batch<100:raise ValueError("actor_batch must be >=100")
        self.actor_batch=actor_batch;self.kernels={}
    def score(self,params,requests,seed,domain,cycle):
        if not requests:return [],0
        n=requests[0][2]
        if n<1 or any(r[2]!=n for r in requests):raise ValueError("Mixed episode counts")
        if n not in self.kernels:self.kernels[n]=make_encoder(n)
        batch=self.actor_batch//n;out=[];steps=0
        for offset in range(0,len(requests),batch):
            chunk=requests[offset:offset+batch];real=len(chunk)
            padded=chunk+[chunk[-1]]*(batch-real)
            hashes=[identity(r) for r,_,_ in padded]
            words=np.array([[domain,cycle,i]+[int(h[k:k+8],16) for k in range(0,64,8)] for (_,i,_),h in zip(padded,hashes)],np.uint32)
            keys=derive_keys(jnp.uint32(seed),jnp.asarray(words),n)
            wins,complete=map(np.asarray,self.kernels[n](params,keys,pack([r for r,_,_ in padded])))
            if not complete[:real].all():raise RuntimeError("Incomplete independent episodes")
            out.extend(wins[:real].sum(axis=1).astype(int).tolist());steps+=batch*n*250
        return out,steps
