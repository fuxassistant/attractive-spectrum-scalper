"""Price-addressed past quote activity and nominal clock references."""
import numpy as np
import pandas as pd

from .paths import NS

REGULAR = (
    ("Tokyo","09:00","Asia/Tokyo"), ("SGE_open","09:00","Asia/Shanghai"),
    ("SGE_AM","10:15","Asia/Shanghai"), ("SGE_PM","14:15","Asia/Shanghai"),
    ("London","08:00","Europe/London"), ("LBMA_AM","10:30","Europe/London"),
    ("SGE_night_open","20:00","Asia/Shanghai"), ("COMEX_legacy","08:20","America/New_York"),
    ("NYSE","09:30","America/New_York"), ("LBMA_PM","15:00","Europe/London"),
    ("London_FX","16:00","Europe/London"), ("GC_settle_open","13:29","America/New_York"),
    ("GC_settle_end","13:30","America/New_York"), ("SGE_night_end","02:30","Asia/Shanghai"))
DATED = [
    ("US_jobs","08:30",{"04-03","05-08","06-05","07-02","08-07","09-04"}),
    ("US_CPI","08:30",{"04-10","05-12","06-10","07-14","08-12","09-11"}),
    ("US_JOLTS","10:00",{"05-05","06-02","06-30","08-04","09-01"}),
    ("FOMC","14:00",{"04-29","06-17","07-29","09-16"}),
    ("Fed_press","14:30",{"04-29","06-17","07-29","09-16"})]


def schedule(day):
    rows = list(REGULAR)
    rows += [(name,clock,"America/New_York") for name,clock,dates in DATED
             if day.startswith("2026-") and day[5:] in dates]
    times = {}
    for name, clock, tz in rows:
        stamp = pd.Timestamp(day+" "+clock, tz=tz)
        if name == "SGE_night_end":
            stamp += pd.Timedelta(days=1)
        times.setdefault(stamp.value, []).append(name)
    return [(t, "+".join(names)) for t,names in sorted(times.items())]


class LevelMemory:
    """Index outgoing quote intervals by absolute price. Query only data preceding decision."""
    def __init__(self, t, b, a, seg):
        # End of each outgoing interval must itself have support, including across session resets.
        valid = (seg[:-1] >= 0) & (seg[:-1] == seg[1:])
        mid20 = b+a
        sp = a-b
        order = np.flatnonzero(valid)
        band = (mid20[order]+5)//10  # nearest 0.50 USD/oz, ties round up
        order = order[np.argsort(band, kind="stable")]
        bands = (mid20[order]+5)//10
        self.groups = {}
        for group in np.split(order, np.flatnonzero(np.diff(bands))+1):
            if not len(group):
                continue
            # Consecutive intervals in the band are one visit. Displacement 30s after
            # a visit is admitted only if all 30s stayed in the original supported epoch.
            arrival = np.r_[True, np.diff(group)!=1]
            changes = sp[group+1]!=sp[group]
            elapsed = (t[group+1]-t[group])/NS
            metrics = np.column_stack((elapsed, elapsed*(sp[group]>=4), changes, arrival))
            arrival_idx = group[arrival]
            due = t[arrival_idx]+30*NS
            k = t.searchsorted(due,"right")-1
            same = (seg[k]==seg[arrival_idx]) & (due-t[k]<=15*NS)
            displacement = (mid20[k[same]]-mid20[arrival_idx[same]])/20
            self.groups[int((mid20[group[0]]+5)//10)] = (
                t[group+1], np.vstack((np.zeros(4),np.cumsum(metrics,axis=0))),
                due[same], np.r_[0.,np.cumsum(displacement)])

    def at(self, price, now, start, side):
        key = int(np.floor(price*2+.5)) if np.isfinite(price) else -1
        if key not in self.groups:
            return [0.,np.nan,np.nan,0.,np.nan,0.]
        ends, sums, due, response = self.groups[key]
        lo, hi = ends.searchsorted([start,now], "right")
        dwell, wide, changes, visits = sums[hi]-sums[lo]
        l,r = due.searchsorted([start+30*NS,now],"right")
        return [dwell, np.log1p(changes/dwell) if dwell>=1 else np.nan,
                wide/dwell if dwell>=1 else np.nan,visits,
                side*(response[r]-response[l])/(r-l) if r>l else np.nan, r-l]


def local_features(row, mid, obs, low30, high30, now, z, anchors, memory, seg_start):
    side = int(row.side)
    # Use up to two hours of confirmed 1/2/5 dollar reversals in this continuous episode.
    zt, zp, zs = z
    l,r = zt.searchsorted([max(seg_start,now-7200*NS),now], "right")
    prices, pubs, names = list(zp[l:r]), list(zt[l:r]), list(zs[l:r])
    for t,name,p in anchors:
        if t<=now and np.isfinite(p):
            prices.append(p); pubs.append(t); names.append(name)
    prices,pubs = np.array(prices),np.asarray(pubs,dtype=np.int64)
    features = {"on_published":float(np.any(np.isclose(prices,mid,rtol=0,atol=1e-8)))}
    for sign,name in ((1,"ahead"),(-1,"back")):
        delta = sign*side*(prices-mid)
        ix = np.flatnonzero(delta>1e-8)
        if len(ix):
            # Nearest; ties resolved by most recent publication.
            i = ix[np.lexsort((-pubs[ix],delta[ix]))[0]]
            level, pub, source = prices[i], pubs[i], names[i]
        else:
            level, pub, source = np.nan, -1, "missing"
        features.update({name+"_px":level,name+"_pub":pub,name+"_src":source,
                         name+"_dist":sign*side*(level-mid)})
        for window,start,end in (("recent",now-900*NS,now),("older",now-7200*NS,now-900*NS)):
            vals = memory.at(level,end,max(start,seg_start),side) if end>seg_start else [0,np.nan,np.nan,0,np.nan,0]
            features.update({name+"_"+window+"_"+field:v for field,v in zip(
                ("dwell","rate","wide","visits","response","mature"), vals)})
        tested = np.isfinite(obs+level) and pub <= now-30*NS
        near_extreme = low30 if side>0 else high30
        features[name+"_cross30"] = (float((obs-level)*side<=-.2 and (mid-level)*side>=.3)
                                     if tested else np.nan)
        features[name+"_retreat30"] = (float((obs-level)*side>=.3 and abs(near_extreme-level)<=.3
                                             and (mid-level)*side>=.3)
                                       if tested else np.nan)
        prior_end=now-30*NS
        prior=memory.at(level,prior_end,max(seg_start,prior_end-900*NS),side) if prior_end>seg_start else [0,np.nan,np.nan,0,np.nan,0]
        for field,v in zip(("dwell","rate","wide","visits"),prior[:4]):
            features[name+"_pre30_"+field]=v
    return features
