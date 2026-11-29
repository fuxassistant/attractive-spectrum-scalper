"""Does a resolved London edge rejection tell the late New York player to change side?"""
from collections import deque
import numpy as np
import pandas as pd

from .coverage import bounds
from .phase_range_minutes import ERAS, SAVE


def design(source):
    frame = source[source.phase.isin(["London","NY"])].sort_values(["signal_ms","phase"]).copy()
    assert not frame.duplicated(["day","phase"]).any()
    london = frame[frame.phase == "London"].set_index("day")
    prior = None
    histories = {side: deque(maxlen=60) for side in (-1, 0, 1)}
    pending = []
    result = []
    for r in frame[frame.phase == "NY"].sort_values("signal_ms").itertuples(index=False, name=None):
        row = dict(zip(frame.columns, r))
        day, now = row["day"], row["signal_ms"]
        recent = london.loc[day] if day in london.index else None
        resolved = (recent is not None and recent.mature_ms < now and np.isfinite(recent.reflect))
        # Direct test of the user's rule. A profitable rejection favors the same mechanism at the NEW edge.
        current_side = (-1 if recent.reflect > 0 else 1) if resolved else 0
        matured = [item for item in pending if item[0] < now]
        for _, state, passed, faded in matured:
            histories[state].append((passed,faded))
        pending = [item for item in pending if item[0] >= now]
        old_side = 0
        if prior is not None:
            age = (pd.Timestamp(day)-pd.Timestamp(prior["day"])).days
            if 0 < age <= 4 and prior["mature_ms"] < now and np.isfinite(prior["pass"] + prior["reflect"]):
                old_side = 1 if prior["pass"] >= prior["reflect"] else -1
        forms = {"pass":1, "fade":-1, "london_copy":current_side or 1,
                 "london_inverse":-current_side if resolved else 1, "london_previous_agree":0,
                 "previous_ny":old_side or 1}
        recent_outcomes = histories[current_side]
        if len(recent_outcomes) >= 20:
            expected = np.mean(recent_outcomes,axis=0)
            forms["prior60_by_london"] = (1 if expected[0]>=expected[1] else -1) if expected.max()>0 else 0
        else:
            forms["prior60_by_london"] = 0
        if resolved and old_side == current_side:
            forms["london_previous_agree"] = current_side
        for name, action in forms.items():
            result.append(dict(day=day, model=name, signal_ms=now,
                               london_cash=recent.reflect if resolved else np.nan,
                               london_mature=recent.mature_ms if resolved else -1,
                               previous_range=row["previous_range"], current_state_examples=len(recent_outcomes),
                               prior_side=old_side, action=action, london_side=current_side,
                               pnl=(row["pass"] if action == 1 else row["reflect"] if action == -1 else 0.),
                               pass_cash=row["pass"], fade_cash=row["reflect"]))
        prior = row
        if np.isfinite(row["pass"] + row["reflect"]):
            pending.append((row["mature_ms"],current_side,row["pass"],row["reflect"]))
    result = pd.DataFrame(result)
    assert (result.london_mature < result.signal_ms).all()
    return result


def summarize(venue, results, registry):
    accounts, cells = [], []
    for era, left, right in ERAS:
        r = registry[registry.day.between(left,right)].set_index("day").sort_index()
        if not len(r):
            continue
        for name, all_rows in results.groupby("model"):
            f = all_rows[all_rows.day.between(left,right)].set_index("day").sort_index()
            net = f.pnl.reindex(r.index)
            if venue == "spot":
                net.loc[r.status.isin(["known_skip_prior_range", "no_contact"])] = 0.
            else:
                # This source enumerates observed GC offers. Retain its recorded-opportunity calendar.
                net.loc[~net.index.isin(f.index)] = 0.
            orders = (f.action != 0).reindex(r.index, fill_value=False)
            group = net.groupby(pd.to_datetime(net.index).to_period("W")).agg(["count","size","sum"])
            w = group["sum"].where(group["count"] == group["size"])
            low, high = bounds(w)
            accounts.append(dict(venue=venue, era=era, model=name, dates=len(net), known=net.count(),
                 offers=len(f), orders=orders.sum(), london_known=f.london_cash.count(), net=net.sum(),
                 known_weeks=w.count(), calendar_weeks=len(w), median_week=w.median(), lower=low, upper=high,
                 without_best3=net.sum()-net.nlargest(3).sum()))
            if name != "pass":
                continue
            for state, g in f.groupby("london_side"):
                z=g.dropna(subset=["pass_cash","fade_cash"])
                if z.empty:
                    continue
                diff=z.pass_cash-z.fade_cash
                cells.append(dict(venue=venue, era=era, london_side=state, paired=len(z),
                    pass_mean=z.pass_cash.mean(), fade_mean=z.fade_cash.mean(), pass_minus_fade=diff.mean(),
                    pass_better=(diff>0).mean(), avg_london_cash=z.london_cash.mean()))
    return accounts, cells


def conditional_nulls(frame):
    result = []
    scored = frame[(frame.model == "pass") & frame.london_side.ne(0)].dropna(subset=["pass_cash","fade_cash"])
    for venue, data in scored.groupby("venue"):
        for era, left, right in ERAS:
            f = data[data.day.between(left,right)].sort_values("signal_ms").reset_index(drop=True)
            if min((f.london_side==1).sum(),(f.london_side==-1).sum()) < 4:
                continue
            payoff=(f.pass_cash-f.fade_cash).to_numpy()
            fail=f.london_side.eq(1).to_numpy()
            actual=payoff[fail].mean()-payoff[~fail].mean()
            for strat in ["month", "quarter_and_previous_range"]:
                grouping=pd.to_datetime(f.day).dt.to_period("M").astype(str)
                if strat == "quarter_and_previous_range":
                    width=pd.cut(f.previous_range,[0,8,16,32,64,np.inf]).astype(str)
                    grouping=pd.to_datetime(f.day).dt.to_period("Q").astype(str)+width
                null=np.zeros(2048)
                rng=np.random.default_rng(3197)
                for ix in f.groupby(grouping).indices.values():
                    # Circularly shift the London outcome in a chronological local block; payouts stay on their original date.
                    offsets=rng.integers(0,len(ix),2048)
                    assigned=fail[ix][(np.arange(len(ix))[None,:]+offsets[:,None])%len(ix)]
                    null+=(assigned*payoff[ix]).sum(1)/fail.sum()-((~assigned)*payoff[ix]).sum(1)/(~fail).sum()
                result.append(dict(venue=venue, era=era, control=strat, on_loss=fail.sum(), on_win=(~fail).sum(),
                    effect=actual, placebo_median=np.median(null), placebo_q025=np.quantile(null,.025),
                    placebo_q975=np.quantile(null,.975), null_at_least=(1+(null>=actual-1e-9).sum())/2049,
                    null_at_most=(1+(null<=actual+1e-9).sum())/2049))
    return pd.DataFrame(result)


def run():
    cases, scores, conditions = [], [], []
    for venue, reference in [("spot","spot_M1_mid_scenario"),("gc","GC_seconds_to_M1_mid_scenario")]:
        table = pd.read_parquet(SAVE / ("scenario_"+venue+".parquet"))
        r = pd.read_parquet(SAVE / (reference+".parquet"))
        reg = r[(r.phase=="NY")&(r.kind=="edge")&(r.organizer=="range")]
        frame = design(table)
        cases.append(frame.assign(venue=venue))
        s,c = summarize(venue, frame, reg)
        scores.extend(s)
        conditions.extend(c)
    case_frame=pd.concat(cases,ignore_index=True)
    case_frame.to_parquet(SAVE/"london_ny_cases.parquet",index=False)
    conditional_nulls(case_frame).to_csv(SAVE/"london_ny_nulls.csv",index=False)
    pd.DataFrame(scores).to_csv(SAVE/"london_ny_accounts.csv",index=False)
    pd.DataFrame(conditions).to_csv(SAVE/"london_ny_conditions.csv",index=False)


if __name__=="__main__":
    run()
