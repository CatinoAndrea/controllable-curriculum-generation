"""Success-probability utility shared across all methods."""
import numpy as np

def learnability(p):
    p=np.asarray(p,dtype=np.float64)
    if np.any(~np.isfinite(p)) or np.any((p<0)|(p>1)):raise ValueError("Invalid probabilities")
    return p*(1-p)

def unbiased_learnability(successes,episodes):
    k=np.asarray(successes,dtype=np.float64)
    if episodes<2 or np.any((k<0)|(k>episodes)):raise ValueError("Invalid Bernoulli counts")
    return k*(episodes-k)/(episodes*(episodes-1))

def lower_tail(rank,score,fraction):
    """Independent ranking/scoring estimate of lower-tail success."""
    a,b=np.asarray(rank),np.asarray(score)
    if a.ndim!=1 or a.shape!=b.shape or not len(a) or not 0<fraction<=1:raise ValueError("Invalid tail")
    learnability(a);learnability(b)
    n=max(1,int(len(a)*fraction))
    ids=np.argsort(a,kind="stable")[:n]
    return float(b[ids].mean()),ids

def empirical_cvar(scores,fraction):
    """Empirical lower-tail CVaR, with fractional weight at the cutoff."""
    x=np.asarray(scores,dtype=np.float64)
    if x.ndim!=1 or not len(x) or not 0<fraction<=1:raise ValueError("Invalid tail")
    learnability(x);x=np.sort(x)
    mass=fraction*len(x);k=int(mass);remainder=mass-k
    return float((x[:k].sum()+(remainder*x[k] if k<len(x) else 0))/mass)
