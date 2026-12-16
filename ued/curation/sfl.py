"""Sampling for Learnability: a fixed pool of 25,000 raw random levels."""
import numpy as np

def select(rows,p,keep=1000):
    p=np.asarray(p,dtype=np.float32)
    if len(rows)!=len(p) or keep<1 or keep>len(rows):raise ValueError("Invalid SFL pool")
    L=p*(1-p)
    # Original SFL order: stable ascending utility, then last keep positions.
    ids=np.argsort(L,kind='stable')[-keep:]
    if not np.isfinite(p[ids]).all():raise ValueError("Nonfinite selected SFL score")
    return [rows[int(i)] for i in ids],p[ids],ids
