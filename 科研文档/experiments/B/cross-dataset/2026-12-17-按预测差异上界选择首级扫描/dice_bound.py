"""Per-region worst Dice loss from replacing a fixed binary prediction by another."""
from math import sqrt, floor
from operator import index


def bound(a,b,c):
    """a=reference volume, b=candidate volume, c=intersection. Dice scale 0 to 1."""
    a,b,c=map(index,(a,b,c))
    if not 0<=c<=min(a,b):
        raise ValueError((a,b,c))
    if not a or not b:
        return float(a!=b)
    x=a-c
    if b<=a:
        return 2*x/(a+x)
    # z is the number of voxels selected from the intersection by an adversarial truth.
    def loss(z):
        return 2*(x*(b+x)+(b-a+x)*z)/((a+x+z)*(b+x+z))
    # Stationary point, using the conjugate to avoid subtracting nearly equal roots.
    t=sqrt(a*(b+x))
    j=floor(t-x*(b+x+t)/(b+x-a))
    return max(loss(z) for z in (0,c,j,j+1) if 0<=z<=c)


def choose(means,switches,tolerance=.005):
    """Select once per parent. No access to targets, individual IDs or timings."""
    for k in ('I','P4'):
        if not switches[k] and all(means[k][r]<=tolerance for r in ('WT','TC','ET')):
            return k
    return 'F'
