"""First upper/lower contest of the pre-open hour, measured from a fixed local clock."""
import numpy as np

from .prepare import NS, clock


def session_contest(s,day,venue,tz,hm):
    opening = clock(day,hm,tz)
    grid = s.t.to_numpy()
    k = grid.searchsorted(opening)
    b,a,g = s.bid.to_numpy(),s.ask.to_numpy(),s.seg.to_numpy()
    m = (b+a)/2
    before = m[k-3600:k]
    ans = dict(date=day,venue=venue,side=0,outcome="no_contest",decision_ns=-1)
    if len(before)!=3600 or np.isfinite(before).mean()<.98 or g[k]<0 or g[k]!=g[k-1]:
        return dict(ans,outcome="unsupported")
    low,high = np.nanmin(before),np.nanmax(before)
    width = high-low
    if width<1:
        return dict(ans,outcome="narrow")
    center = (high+low)/2
    trend = np.nanmean(before[-300:])-np.nanmean(before[:300])
    ans.update(low=low,high=high,width=width,trend=trend)
    for i in range(k,k+900):
        if g[i]!=g[k]:
            return dict(ans,outcome="unsupported")
        sign = 1 if m[i]>=high-.1*width else -1 if m[i]<=low+.1*width else 0
        if sign:
            break
    else:
        return ans
    outer = high+.25*width if sign==1 else low-.25*width
    ans.update(side=sign,decision_ns=grid[i],aligned=int(sign*trend>0),
               approach=sign*trend/width,open_delay=i-k)
    count_out,count_back = 0,0
    for j in range(i+1,i+3601):
        if j>=len(g) or g[j]!=g[i]:
            return dict(ans,outcome="censored")
        fwd = b[j] if sign==1 else a[j]
        back = a[j] if sign==1 else b[j]
        count_out = count_out+1 if (fwd-outer)*sign>=0 else 0
        count_back = count_back+1 if (center-back)*sign>=0 else 0
        if count_out>=30 or count_back>=30:
            return dict(ans,outcome="expand" if count_out>=30 else "reject",mature_ns=grid[j])
    return dict(ans,outcome="unresolved",mature_ns=grid[i+3600])
