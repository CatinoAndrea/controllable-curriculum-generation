import numpy as np
from numba import njit
@njit(cache=True)
def raster_kernel(edges):
    grid=np.full((13,13),2,np.int8)
    for i in range(36):
        y=i//6;x=i%6;grid[2*y+1,2*x+1]=1
    for a,b in edges:
        ya,xa=a//6,a%6;yb,xb=b//6,b%6
        grid[ya+yb+1,xa+xb+1]=1
    return grid
