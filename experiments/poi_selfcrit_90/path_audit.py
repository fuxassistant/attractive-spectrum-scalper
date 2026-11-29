"""Independent first-event reconstruction and the fate of an observable correction."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from experiments.poi_route_risk.prepare import CACHE, NS, quotes


OUT = Path("research_results/poi_selfcrit_90")
PRIMARY = {"FORWARD": "CONTINUE", "BACK": "RETURN", "TIMEOUT": "TIMEOUT"}
SECONDARY = {"FORWARD": "RECLAIM_B", "BACK": "EXTEND_AGAINST", "TIMEOUT": "TIMEOUT"}


def race(path, upper, lower):
    """Index is the thirtieth qualifying observation, never the first touch."""
    state = np.where(path >= upper, 1, np.where(path <= lower, -1, 0))
    if not len(state):
        return "TIMEOUT", -1
    edges = np.r_[0, np.flatnonzero(np.diff(state)) + 1, len(state)]
    long_enough = (np.diff(edges) >= 30) & (state[edges[:-1]] != 0)
    winners = np.flatnonzero(long_enough)
    if not len(winners):
        return "TIMEOUT", -1
    i = edges[winners[0]]
    return ("FORWARD" if state[i] > 0 else "BACK"), int(i + 29)


def continuous_event(t, mid, end_ns, upper, lower):
    """Price stays at a valid last quote until the next supported update/end."""
    state = np.where(mid >= upper, 1, np.where(mid <= lower, -1, 0))
    if not len(t):
        return "TIMEOUT", -1
    starts = np.r_[0, np.flatnonzero(np.diff(state)) + 1]
    ends = np.r_[t[starts[1:]], end_ns]
    valid = (ends - t[starts] >= 30 * NS) & (state[starts] != 0)
    hits = np.flatnonzero(valid)
    if not len(hits):
        return "TIMEOUT", -1
    i = starts[hits[0]]
    return ("CONTINUE" if state[i] > 0 else "RETURN"), int(t[i] + 30 * NS)


def summarize_rows(day, group):
    sec = pd.read_parquet(CACHE / day / "seconds.parquet",
                          columns=["t", "bid", "ask", "seg", "vw60", "vw300", "sd300"])
    t = sec.t.to_numpy()
    mid = (sec.bid.to_numpy() + sec.ask.to_numpy()) / 2
    seg = sec.seg.to_numpy()
    ends = np.r_[np.flatnonzero(np.diff(seg)) + 1, len(seg)]
    result = []
    for row in group.itertuples(index=False):
        start = t.searchsorted(row.origin_ns, "right")
        if start >= len(t) or seg[start] != row.seg:
            end = start
        else:
            end = ends[ends.searchsorted(start, "right")]
        end = min(end, t.searchsorted(row.deadline_ns, "right"))
        complete = end > start and t[end-1] == row.deadline_ns // NS * NS and row.deadline_ns <= t[-1]
        path = (mid[start:end] - row.b_center) * row.side
        c = (row.c_center-row.b_center) * row.side - .5
        typ, j = race(path, c, -1.)
        event = PRIMARY[typ] if j >= 0 or complete else "UNKNOWN"
        at = t[start+j] if j >= 0 else -1
        cut60 = t.searchsorted(row.origin_ns + 3600*NS, "right")
        early_type, early_j = race(path[:max(0,cut60-start)], c, -1.)
        early_complete = (end >= cut60 and row.origin_ns + 3600*NS <= t[-1])
        early = PRIMARY[early_type] if early_j >= 0 or early_complete else "UNKNOWN"
        info = dict(episode_id=row.episode_id, date=day, split=row.split, selected=row.selected,
                    primary90=event, primary60=early, actual_ns=at, time_min=(at-row.origin_ns)/NS/60 if at>0 else np.nan)
        if event == "RETURN":
            obs = start+j
            p = path[j]
            r = row.structural_r
            branch, k = race(path[j+1:], .5, p-r)
            info["second"] = SECONDARY[branch] if k>=0 or complete else "UNKNOWN"
            info["return_excursion"] = -p
            info["risk"] = r
            info["side"] = row.side
            info["second_ns"] = t[obs+1+k] if k>=0 else -1
            for lag in (15, 60, 300):
                ok = obs >= lag and seg[obs-lag] == row.seg
                info[f"approach{lag}"] = (mid[obs]-mid[obs-lag])*row.side if ok else np.nan
            info["gap_vwap60"] = (mid[obs]-sec.vw60.iat[obs])*row.side
            info["gap_vwap300"] = (mid[obs]-sec.vw300.iat[obs])*row.side
            info["sd300"] = sec.sd300.iat[obs]
        result.append(info)
    return result


def native_check(episodes):
    sources = json.loads((CACHE.parent / "sources.json").read_text())
    lookup = {s["date"]:s for s in sources}
    results = []
    for day, rows in episodes[episodes.selected].groupby("date",sort=True):
        tt, bid, ask, sg, _ = quotes(lookup[day])
        bell = pd.Timestamp(day + " 17:00",tz="America/New_York").value
        ends = np.r_[np.flatnonzero(np.diff(sg)) + 1, len(sg)]
        for row in rows.itertuples(index=False):
            origin = row.origin_ns
            i = tt.searchsorted(origin, "right") - 1
            if i < 0 or sg[i] != row.seg or tt[i] != origin:
                raise AssertionError(f"Native origin missing for {row.episode_id}")
            stop = ends[ends.searchsorted(i,"right")]
            until = min(bell, row.deadline_ns, tt[stop-1])
            last = tt.searchsorted(until,"right")
            t = tt[i:last]
            d = ((bid[i:last]+ask[i:last])/(2*NS)-row.b_center)*row.side
            c = (row.c_center-row.b_center)*row.side-.5
            event, at = continuous_event(t, d, until, c, -1.)
            if at < 0 and until < row.deadline_ns:
                event = "UNKNOWN"
            results.append(dict(episode_id=row.episode_id, date=day, split=row.split, native=event,
                                native_event_ns=at, sampled=row.outcome))
    df = pd.DataFrame(results)
    df.to_csv(OUT/"native_duration_check.csv", index=False)
    return pd.crosstab(df.sampled,df.native).to_dict()


def next_stage(a):
    # No training timeout exists for this secondary race. Score the conditional
    # side on resolved races; the coverage table retains timeouts and gaps.
    labels = ["RECLAIM_B","EXTEND_AGAINST"]
    data = a[a.primary90.eq("RETURN") & a.second.isin(labels)].copy()
    base = ["time_min","return_excursion","risk","side"]
    detail = ["approach15","approach60","approach300","gap_vwap60","gap_vwap300","sd300"]
    train = data.split.eq("train")
    res = []
    for name, features in (("geometry",base),("return_evidence",base+detail)):
        model = HistGradientBoostingClassifier(max_iter=16,max_leaf_nodes=7,min_samples_leaf=40,
                                               learning_rate=.12,l2_regularization=2.,early_stopping=False,
                                               random_state=910)
        with threadpool_limits(2):
            model.fit(data.loc[train,features], data.loc[train,"second"])
            for split in ("cal","test"):
                rows = data[data.split.eq(split)].copy()
                prob = pd.DataFrame(model.predict_proba(rows[features]), columns=model.classes_, index=rows.index)
                prob = prob.reindex(columns=labels, fill_value=0)
                idx = [labels.index(y) for y in rows.second]
                rows["loss"] = -np.log(np.maximum(1e-12,prob.to_numpy()[np.arange(len(prob)),idx]))
                rows["p_extend"] = prob.EXTEND_AGAINST
                for cohort, group in (("all",rows),("selected",rows[rows.selected])):
                    res.append(dict(model=name,split=split,cohort=cohort,n=len(group),days=group.date.nunique(),
                                    logloss=group.loss.mean(),p_extend=group.p_extend.mean(),
                                    actual_extend=group.second.eq("EXTEND_AGAINST").mean()))
    pd.DataFrame(res).to_csv(OUT/"return_forecast.csv", index=False)


def main(native=False):
    episodes = pd.read_parquet(OUT/"episodes.parquet")
    rows = [r for day,g in episodes.groupby("date") for r in summarize_rows(day,g)]
    a = pd.DataFrame(rows)
    matched = a.merge(episodes[["episode_id","outcome","event_ns"]],validate="one_to_one")
    assert matched.primary90.eq(matched.outcome).all(), matched.loc[matched.primary90.ne(matched.outcome)].head()
    observed = matched.actual_ns.gt(0)
    assert matched.loc[observed,"actual_ns"].eq(matched.loc[observed,"event_ns"]).all()
    a.to_parquet(OUT/"second_stage.parquet",index=False)
    a.groupby(["split","selected","primary60","primary90"]).size().rename("n").to_csv(OUT/"sixty_vs_ninety.csv")
    a.groupby(["split","selected","second"]).size().rename("n").to_csv(OUT/"after_return.csv")
    next_stage(a)
    if native:
        print(native_check(episodes),flush=True)
    print(f"Independently reconstructed {len(a)} episodes; {observed.sum()} exact first events.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native",action="store_true")
    main(parser.parse_args().native)
