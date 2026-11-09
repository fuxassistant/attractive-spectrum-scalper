"""Separate Brownian, exact lattice and conditional sign-randomization nulls.

Brownian formulas are adapted from the archived cognition/path_null.py. Rounding
a barrier is not a lattice probability solver. No function reconstructs MBO flow.
"""
from __future__ import annotations
from math import erfc
import numpy as np
from numba import njit


def round_barrier_to_grid(distance, grid=.05):
    if not np.isfinite(grid) or grid <= 0: raise ValueError('Positive grid required')
    d=np.asarray(distance, float)
    if np.any(~np.isfinite(d)) or np.any(d<0): raise ValueError('Nonnegative finite distance required')
    return np.ceil(d/grid-1e-12)*grid


def _brownian_upper(x, width, variance):
    x,width,variance=np.broadcast_arrays(x,width,variance)
    out=np.zeros(x.shape); rho=variance/width**2
    small=(rho<.5)&(variance>0); large=rho>=.5
    if small.any():
        a=(width[small]-x[small])[None,:]+2*np.arange(-8,9)[:,None]*width[small]
        out[small]=np.sum(np.sign(a)*np.vectorize(erfc)(np.abs(a)/np.sqrt(2*variance[small])),axis=0)
    if large.any():
        n=np.arange(1,81)[:,None]
        terms=2*(-1.)**(n+1)/(n*np.pi)*np.sin(n*np.pi*x[large]/width[large])*np.exp(-(n*np.pi)**2*rho[large]/2)
        out[large]=x[large]/width[large]-terms.sum(axis=0)
    return np.clip(out,0,1)


def brownian_race(up, down, sigma, seconds):
    """First upper/lower hit by deadline and no hit; driftless constant sigma."""
    u,d,s,t=np.broadcast_arrays(*[np.asarray(v,float) for v in (up,down,sigma,seconds)])
    if any(np.any(~np.isfinite(v)) for v in (u,d,s,t)) or np.any(u<=0) or np.any(d<=0) or np.any(s<0) or np.any(t<0):
        raise ValueError('Finite positive barriers and nonnegative volatility/time required')
    pu=_brownian_upper(d,u+d,s*s*t);pd=_brownian_upper(u,u+d,s*s*t)
    return pu,pd,np.clip(1-pu-pd,0,1)


def _positive_integer(name,value,zero=False):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<(0 if zero else 1):
        raise ValueError(name+' must be an integer in range')
    return int(value)


def lattice_race(up_ticks,down_ticks,steps):
    """Exact finite-step +/- one-tick fair walk, with absorbing barriers."""
    u=_positive_integer('up',up_ticks);d=_positive_integer('down',down_ticks)
    n=_positive_integer('steps',steps,True)
    p=np.zeros(u+d-1);p[d-1]=1.;upper=lower=0.
    for _ in range(n):
        lower+=.5*p[0];upper+=.5*p[-1]
        new=np.zeros_like(p);new[1:]+=.5*p[:-1];new[:-1]+=.5*p[1:];p=new
    return upper,lower,float(p.sum())


def lattice_extension_survival(drawdown_ticks,extra_ticks):
    """P(maximum extension >= m ticks before n-tick drawdown), from a maximum.

    Each next maximum is reached with probability n/(n+1). There is an atom
    1/(n+1) at zero extension. Mean extension = n ticks, not a continuous law.
    """
    n=_positive_integer('drawdown',drawdown_ticks)
    m=np.asarray(extra_ticks)
    if np.any(m<0) or np.any(m!=np.floor(m)):raise ValueError('Nonnegative integer extension required')
    return (n/(n+1))**m


@njit(cache=True)
def _flip(price,time,valid,epoch,signs,max_age):
    result=price.copy();segment=np.full(len(price),-1,np.int64);current=-1
    for i in range(len(price)):
        if not valid[i]:continue
        if i==0 or not valid[i-1] or epoch[i]!=epoch[i-1] or time[i]-time[i-1]>=max_age:
            current+=1;result[i]=price[i]
        else:result[i]=result[i-1]+(price[i]-price[i-1])*signs[i]
        segment[i]=current
    return result,segment


def sign_flipped(price_nano,available_ns,valid,epoch,*,seed=0,max_age_ns=30_000_000_000):
    """Randomize each observed increment sign; preserve magnitudes and clocks.

    Each supported segment starts at its own first observed price. Invalid rows,
    epoch changes and gaps never carry synthetic inventory/history across them.
    Prefix invariance is required: future prices do not set range or anchors.
    """
    p,t,e=[np.asarray(v) for v in (price_nano,available_ns,epoch)];v=np.asarray(valid,bool)
    if any(a.ndim!=1 or len(a)!=len(p) for a in (p,t,e,v)):raise ValueError('Aligned vectors required')
    if any(not np.issubdtype(a.dtype,np.integer) for a in (p,t,e)):raise TypeError('Integer prices and clocks required')
    if np.any(np.diff(t)<0):raise ValueError('Clock order required')
    age=_positive_integer('max_age',max_age_ns)
    signs=np.random.default_rng(seed).integers(0,2,len(p),dtype=np.int64)*2-1
    result,segment=_flip(p.astype(np.int64),t.astype(np.int64),v,e.astype(np.int64),signs,age)
    if np.any(result[v]<=0):raise ValueError('Synthetic additive price reached nonpositive values; do not clip')
    return result,segment
