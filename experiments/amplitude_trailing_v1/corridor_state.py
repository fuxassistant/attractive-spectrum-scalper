"""Causal tilted corridor fitted on formation, with its later life observed separately."""
import numpy as np
from numba import njit

FEATURES = ["width","slope_half_w","position","low_visits","high_visits","cycles","center_crosses",
            "low_age_frac","high_age_frac","low_dwell","high_dwell","outside","longest_outside_frac",
            "low_shift","high_shift","compression","one_sided_compression","atr_ratio","efficiency",
            "abs_dist_mid","low_reaction_w","high_reaction_w","mean_transit_frac","relative_spread"]


@njit(cache=True)
def features(mid, spread, tilted):
    # The last sample is the actual wall clock. Formation excludes its midpoint.
    half=(len(mid)-1)//2
    left=mid[:half]
    b=np.empty(4)
    c=np.empty(4)
    for j in range(4):
        i0=j*half//4
        i1=(j+1)*half//4
        b[j]=np.median(left[i0:i1])
        c[j]=(i0+i1-1)/2
    slopes=np.empty(6)
    k=0
    for j in range(1,4):
        for i in range(j):
            slopes[k]=(b[j]-b[i])/(c[j]-c[i])
            k+=1
    rawwidth=np.ptp(left)
    limit=1.5*rawwidth/half
    slope=max(-limit,min(limit,np.median(slopes))) if tilted else 0.
    projected=left-slope*np.arange(half)
    lo=np.quantile(projected,.10)
    hi=np.quantile(projected,.90)
    width=hi-lo
    output=np.full(24,np.nan)
    if width<.50-1e-8:
        return lo+slope*(2*half),hi+slope*(2*half),output
    z=(mid[half:]-(lo+slope*np.arange(half,2*half+1)))/width
    low_armed=False
    high_armed=False
    last=0
    center=0
    crosses=0
    halves=0
    low_count=high_count=0
    low_idx=high_idx=-1
    low_dwell=high_dwell=outside=out_run=max_out=0
    low_reaction=high_reaction=0.
    last_visit=-1
    transit=0.
    for i,p in enumerate(z):
        newcenter=-1 if p<=.4 else 1 if p>=.6 else 0
        if newcenter:
            crosses+=int(center and center!=newcenter)
            center=newcenter
        low_armed|=p>=.35
        high_armed|=p<=.65
        low_contact=-.15<=p<=.15
        high_contact=.85<=p<=1.15
        low_dwell+=int(low_contact)
        high_dwell+=int(high_contact)
        if p<0 or p>1:
            outside+=1
            out_run+=1
            max_out=max(max_out,out_run)
        else:
            out_run=0
        side=0
        if low_armed and low_contact:
            low_armed=False
            low_count+=1
            low_idx=i
            low_reaction=0.
            side=-1
        elif high_armed and high_contact:
            high_armed=False
            high_count+=1
            high_idx=i
            high_reaction=0.
            side=1
        if side:
            if last and side!=last:
                transit+=i-last_visit
                halves+=1
            last=side
            last_visit=i
        if low_idx>=0:
            low_reaction=max(low_reaction,p-z[low_idx])
        if high_idx>=0:
            high_reaction=max(high_reaction,z[high_idx]-p)
    bottom,top=np.quantile(z,.1),np.quantile(z,.9)-1
    obs=np.abs(np.diff(mid[half:]))
    initial=np.mean(np.abs(np.diff(left)))
    total=np.sum(obs)
    vals=(width,slope*half/width,z[-1],float(low_count),float(high_count),float(halves//2),float(crosses),
          (half-low_idx)/half if low_idx>=0 else -1.,(half-high_idx)/half if high_idx>=0 else -1.,
          low_dwell/len(z),high_dwell/len(z),outside/len(z),max_out/len(z),
          bottom,top,bottom-top,abs(bottom+top),np.mean(obs)/max(initial,.01),
          abs(mid[-1]-mid[half])/max(total,.01),abs(z[-1]-.5),
          low_reaction if low_idx>=0 else -1.,high_reaction if high_idx>=0 else -1.,
          transit/halves/half if halves else -1.,spread/width)
    for j in range(len(vals)):
        output[j]=vals[j]
    return lo+slope*2*half, hi+slope*2*half,output
