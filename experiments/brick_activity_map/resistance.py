"""September GCZ6, two decision clocks. Outcome-independent September protocol."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "research_results/poi_stall_transfer/map"
OUT = ROOT / "research_results/brick_activity_map/resistance"
NS = 10**9
HALF_TICK = NS // 20
BASE = ["trend180", "trend60", "range60", "hour", "side", "spread", "offset", "vw_gap"]
EXTRA = ["burst", "wide", "tape", "dwell", "eff", "activity"]


def read(path, name, cols=None, filters=None):
    return pd.read_parquet(path / (name + ".parquet"), columns=cols, filters=filters)


def session(path, cut_hour=19):
    day = path.name
    start = pd.Timestamp(day, tz="UTC").value
    end = start + cut_hour * 3600 * NS
    s = read(path, "seconds", filters=[("t", "<=", end)]).set_index("t")
    z = read(path, "zones", filters=[("origin", "==", 0), ("sc", ">=", 100), ("t", "<=", end)])
    zones = {key: g.t.sort_values().to_numpy() for key, g in z.groupby(["seg", "center"])}
    q = read(path, "quotes", ["available_ns","bid_nano","ask_nano","seg"],
             [("available_ns", ">=", start + (7*3600-200)*NS), ("available_ns", "<=", end)])
    t, bid, ask, seg = (q[col].to_numpy() for col in q)
    assert (np.diff(t) > 0).all()
    valid = seg >= 0
    mid = np.where(valid, (bid + ask) // (2 * HALF_TICK), 0)
    spread = np.where(valid, (ask - bid) // HALF_TICK, 0)
    breaks = np.r_[True, (~valid[1:]) | (~valid[:-1]) | (seg[1:] != seg[:-1]) | (np.diff(t) > 5*NS)]
    epoch = breaks.cumsum()
    second = ((s.bid+s.ask)*10).round().to_numpy()
    clocks = s.index.to_numpy()
    assert (np.diff(clocks) == NS).all() and clocks[0] == start
    idx = np.searchsorted(t, clocks, side="right") - 1
    tr = read(path, "trades", filters=[("ts_recv", "<=", end)])
    tt = tr.ts_recv.to_numpy()
    tp = np.rint(tr.price.to_numpy()*20).astype(int)
    qty = tr["size"].to_numpy()
    rows = []
    last = {"poi": -1000, "grid": -1000}

    def outcome(i, side):
        j = idx[i]
        a = mid[j]
        stop = min(i+60, len(idx)-1)
        k = idx[stop]
        # Price before any support loss is still usable for a first touch.
        stop_ns = min(clocks[stop], t[k]+5*NS)
        gap = np.flatnonzero(epoch[j:k+1] != epoch[j])
        if len(gap):
            k = j + gap[0] - 1
            stop_ns = min(t[k]+5*NS, t[k+1]-1)
        move = side*(mid[j+1:k+1]-a)
        hit = np.flatnonzero(np.abs(move) >= 20)
        complete = stop_ns >= clocks[i]+60*NS
        label = ("follow" if move[hit[0]] > 0 else "bounce") if len(hit) else ("stall" if complete else "unknown")
        k30 = t.searchsorted(clocks[i]+30*NS, "right")
        path30 = side*(mid[j:min(k30,k+1)]-a)
        no_progress = float(max(path30)<10) if stop_ns>=clocks[i]+30*NS and i+30<len(idx) else np.nan
        return label, no_progress

    for i in range(7*3600, min(19*3600, len(idx))):
        if not s.entry_native.iat[i] or idx[i-180] < 0:
            continue
        j = idx[i]
        if epoch[j] != epoch[idx[i-180]] or not valid[j]:
            continue
        v = second[i]
        advance = v-second[i-180]
        if abs(advance)<40:
            continue
        side = 1 if advance>0 else -1
        level = int(np.floor((v+5)/10))*10
        if side*(level-second[i-60])<20 or side*(level-second[i-5])<10:
            continue
        if abs(v-level)>5 or abs(second[i-1]-level)<=5:
            continue
        clock = clocks[i]
        pubs = zones.get((seg[j],level/20),np.array([],dtype="int64"))
        old = np.searchsorted(pubs,clock-10*NS,side="right")-1
        active = old>=0 and clock-pubs[old]<=7200*NS
        kind = "poi" if active else "grid"
        if not active and len(pubs) and np.searchsorted(pubs,clock,"right")>old+1:
            continue
        if i-last[kind]<60:
            continue
        # Transitions bucketed by pre-update midpoint. Include dwell through the clock.
        l = idx[i-5]
        m = mid[l:j+1]
        local = np.abs(m-level)<=10
        dwell_ns = np.diff(np.r_[clocks[i-5], t[l+1:j+1], clock])
        dwell = dwell_ns[local].sum()/NS
        if dwell < .5:
            continue
        ds = np.diff(spread[l:j+1])
        rate = np.sum((ds!=0) & local[:-1])/dwell
        earlier = spread[idx[i-65]:l+1]
        past_rate = np.count_nonzero(np.diff(earlier))/60
        burst = (rate+1)/(past_rate+1)
        first, after = np.searchsorted(tt,[clock-5*NS,clock],side="right")
        take = np.abs(tp[first:after]-level)<=10
        tape = qty[first:after][take].sum()/dwell
        travel = np.abs(np.diff(m)).sum()
        last[kind] = i
        rec = dict(day=day, i=i, kind=kind, side=side, level=level/20, contact=i,
                   pub_ns=int(pubs[old]) if active else 0, phase="contact",
                   trend180=abs(advance)/20, trend60=side*(v-second[i-60])/20,
                   range60=np.ptp(second[i-60:i+1])/20, hour=i/3600,
                   spread=spread[j]/2, offset=side*(v-level)/20,
                   vw_gap=side*(v/20-s.vw300.iat[i]), activity=np.log1p(rate),
                   burst=np.log(burst), hot=burst>=2, wide=dwell_ns[local & (spread[l:j+1]>=8)].sum()/(dwell*NS),
                   tape=np.log1p(tape), dwell=dwell, eff=abs(m[-1]-m[0])/max(travel,1))
        label, slow = outcome(i,side)
        rows.append(dict(rec, label=label, slow=slow))
        # Three consecutive 1s observations >= 0.5 beyond the previously fixed POI.
        # The new outcome race starts from the current price at the third observation.
        for k in range(i+1,min(i+61,len(idx))):
            if epoch[idx[k]]!=epoch[j] or clocks[k]-t[idx[k]]>NS:
                break
            if k<i+3 or not np.all(side*(second[k-2:k+1]-level)>=10):
                continue
            label, slow = outcome(k,side)
            rows.append(dict(rec,i=k,phase="accepted",offset=side*(second[k]-level)/20,
                             spread=spread[idx[k]]/2,label=label,slow=slow))
            break
    return pd.DataFrame(rows)


def reports(df):
    df["period"] = np.select([df.day < "2026-09-21",df.day=="2026-09-23"],
                             ["early","chart_day"],default="late")
    df["resolved"] = df.label.isin(["follow","bounce"])
    groups = ["period","phase","kind","hot"]
    counts = df.groupby(groups+["label"]).size().unstack(fill_value=0)
    counts.join(df.groupby(groups).slow.agg(["mean","count"])).to_csv(OUT/"counts.csv")
    rows, scores = [], []
    for (phase,kind), g in df.groupby(["phase","kind"]):
        for target in ["resolved","follow","bounce","stall","slow"]:
            sub = g[g.slow.notna()] if target=="slow" else g[g.label.ne("unknown")]
            y = sub.slow if target=="slow" else (sub.resolved if target=="resolved" else sub.label.eq(target))
            train, test = sub.period.eq("early"),sub.period.eq("late")
            if y[train].nunique()<2 or not test.any():
                continue
            for name, cols in [("frequency",[]),("geometry",BASE),("map",BASE+EXTRA)]:
                if cols:
                    model = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500))
                    model.fit(sub.loc[train,cols], y[train])
                    prob = model.predict_proba(sub.loc[test,cols])[:,1]
                else:
                    prob = np.repeat(y[train].mean(),test.sum())
                loss = (prob-y[test].to_numpy(dtype=float))**2
                scores.append(dict(phase=phase,kind=kind,target=target,model=name,n=test.sum(),
                                   brier=brier_score_loss(y[test],prob),rate=y[test].mean()))
                rows.extend(dict(phase=phase,kind=kind,target=target,model=name,day=d,i=i,p=p,loss=e)
                            for d,i,p,e in zip(sub.day[test],sub.i[test],prob,loss))
    pd.DataFrame(scores).to_csv(OUT/"scores.csv",index=False)
    pd.DataFrame(rows).to_parquet(OUT/"predictions.parquet",index=False)
    return df


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    parts = [session(path) for path in sorted(DATA.iterdir()) if (path/"quotes.parquet").exists()]
    d = reports(pd.concat(parts,ignore_index=True))
    d.to_parquet(OUT/"events.parquet",index=False)
    truncated = session(DATA/"2026-09-22",cut_hour=14)
    full = d[d.day.eq("2026-09-22") & d.i.le(14*3600-60)]
    cols = truncated.columns
    pd.testing.assert_frame_equal(full[cols].reset_index(drop=True),
                                  truncated[truncated.i.le(14*3600-60)].reset_index(drop=True))
    (OUT/"checks.json").write_text(json.dumps(dict(days=d.day.nunique(),prefix=len(full))))


if __name__=="__main__":
    main()
