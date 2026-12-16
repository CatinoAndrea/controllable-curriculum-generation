"""Numba-compiled structural metrics and deterministic endpoint selection."""
import numpy as np
from numba import njit
N=13
C=169
@njit(cache=True)
def walk(free,start):
    q=np.empty(C,np.int32);d=np.full(C,-1,np.int32)
    q[0]=start;d[start]=0;head=0;tail=1
    while head<tail:
        v=q[head];head+=1;y=v//N;x=v%N
        for k in range(4):
            w=-1
            if k==0 and y>0:w=v-N
            elif k==1 and y<N-1:w=v+N
            elif k==2 and x>0:w=v-1
            elif k==3 and x<N-1:w=v+1
            if w>=0 and free[w] and d[w]<0:
                q[tail]=w;tail+=1;d[w]=d[v]+1
    return q,d,tail
@njit(cache=True)
def pick(qs,ds,ns,sources,draws,target):
    best_gap=100000;best_r=2.;best_a=-1;best_b=-1;best_d=-1;k=0
    for i in range(len(sources)):
        a=sources[i]
        for j in range(1,ns[i]):
            b=qs[i,j];d=ds[i,b];gap=abs(d-target);r=draws[k];k+=1
            if gap<best_gap or (gap==best_gap and (r<best_r or (r==best_r and (a<best_a or (a==best_a and b<best_b))))):
                best_gap=gap;best_r=r;best_a=a;best_b=b;best_d=d
    return best_a,best_b,best_d
@njit(cache=True)
def metric_kernel(free):
    walls=0;dead=0;degree3=0;cross=0;deg_sum=0;n=0;comps=0
    seen=np.zeros(C,np.bool_)
    for v in range(C):
        if not free[v]:walls+=1;continue
        n+=1;y=v//N;x=v%N;deg=0
        if y>0 and free[v-N]:deg+=1
        if y<N-1 and free[v+N]:deg+=1
        if x>0 and free[v-1]:deg+=1
        if x<N-1 and free[v+1]:deg+=1
        deg_sum+=deg
        if deg==1:dead+=1
        if deg>=3:degree3+=1
        if deg==4 and not free[v-N-1] and not free[v-N+1] and not free[v+N-1] and not free[v+N+1]:cross+=1
        if not seen[v]:
            comps+=1;q,d,k=walk(free,v)
            for i in range(k):seen[q[i]]=True
    return comps,dead,cross,deg_sum//2-n+comps,walls,degree3
def free_array(grid):return np.asarray(grid,dtype=np.int8).reshape(C)!=2
def bfs(grid,start):
    q,d,n=walk(free_array(grid),start[0]*N+start[1])
    return {divmod(int(v),N):int(d[v]) for v in q[:n]}
def connected_components_and_metrics(grid):
    c,d,j,cy,w,d3=map(int,metric_kernel(free_array(grid)))
    return dict(regions=c,dead=d,junction=j,cycles=cy,wall_density=w/C,walls=w,degree3=d3)
def choose_endpoints(grid,target_path,rng,source_count=15):
    positions=[(y,x) for y in range(N) for x in range(N) if grid[y][x]==1]
    sources=rng.sample(positions,min(source_count,len(positions)))
    src=np.array([y*N+x for y,x in sources],dtype=np.int32)
    qs,ds,ns=all_walk_reuse(free_array(grid),src)
    n=int(np.sum(ns)-len(ns))
    if n==0:raise ValueError("min() arg is an empty sequence")
    draws=np.asarray([rng.random() for _ in range(n)],dtype=np.float64)
    a,b,d=pick(qs,ds,ns,src,draws,target_path)
    ay,ax=divmod(int(a),N);by,bx=divmod(int(b),N)
    grid[ay][ax]=3;grid[by][bx]=4
    return int(d)



NEIGH=np.full((C,4),-1,np.int32)
for v in range(C):
    y,x=divmod(v,N)
    NEIGH[v]=[v-N if y else -1,v+N if y<N-1 else -1,v-1 if x else -1,v+1 if x<N-1 else -1]

@njit(cache=True)
def all_walk_reuse(free,sources):
    qs=np.empty((len(sources),C),np.int32)
    ds=np.full((len(sources),C),-1,np.int32)
    ns=np.empty(len(sources),np.int32)
    for i in range(len(sources)):
        start=sources[i];q=qs[i];d=ds[i];q[0]=start;d[start]=0;head=0;tail=1
        while head<tail:
            v=q[head];head+=1
            for k in range(4):
                w=NEIGH[v,k]
                if w>=0 and free[w] and d[w]<0:
                    q[tail]=w;tail+=1;d[w]=d[v]+1
        ns[i]=tail
    return qs,ds,ns

SIZE=13
CELLS=169

def matches(row,action):
    if action["metric"]=="wall_density":
        return abs(row["actual"]["wall_density"]-action["target"])<=.5/CELLS+1e-10
    return row["actual"][action["metric"]]==action["target"]
