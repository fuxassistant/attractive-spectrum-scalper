"""Assemble frozen common and family queues and audit geometry versus executable cash."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
RUN = HERE.parent
RESEARCH = RUN.parent
OLD = RESEARCH / "gc_session_trend_20261124"
PATHS = RESEARCH / "gc_break_risk_20261124/data/paths.parquet"
NS = 10**9
FIRST = "2025-11-03"
LAST = "2026-09-01"


def fixed_queue(frame):
    selected = np.zeros(len(frame), dtype=bool)
    free = -1
    for i, (signal, close) in enumerate(zip(frame.signal_ns, frame.exit_ns)):
        if signal >= free:
            selected[i] = True
            free = close if close >= 0 else signal + 901 * NS
    return selected


def as_week(dates):
    stamp = pd.to_datetime(dates)
    return (stamp - pd.to_timedelta(stamp.dt.dayofweek, unit="D")).dt.strftime("%Y-%m-%d")


def published_neural_risk(meta):
    """Join only complete external forecast generations from the baseline encoders."""
    result={}
    test=meta.fold_id.ge(0)
    for family,variant in [("mamba","mamba_core"),("lstm","base")]:
        path=RUN/family/"predictions.parquet"
        if not path.exists():continue
        source=pd.read_parquet(path,columns=["origin_id","variant","p_break"])
        source=source[source.variant.eq(variant)].set_index("origin_id",verify_integrity=True)
        if set(meta.loc[test,"origin_id"])!=set(source.index):continue
        risk=meta.origin_id.map(source.p_break).to_numpy()
        assert np.isfinite(risk[test]).all()
        result[family]=risk
    return result


def experimental_risks(meta):
    upgrades=published_neural_risk(meta)
    intensity_file=RUN/"data/intensity_oof.parquet"
    if intensity_file.exists():
        risk_frame=pd.read_parquet(intensity_file,columns=["origin_id","y_intensity_run_p"]).set_index("origin_id",verify_integrity=True)
        test=meta.fold_id.ge(0)
        if set(meta.loc[test,"origin_id"]).issubset(risk_frame.index):
            risk=meta.origin_id.map(risk_frame.y_intensity_run_p).to_numpy()
            assert np.isfinite(risk[test]).all()
            upgrades["intensity"]=risk
    flat_file=RUN/"data/flat/break_flat.parquet"
    if flat_file.exists():
        flat=pd.read_parquet(flat_file,columns=["origin_id","p_flat","p_flat_recent"]).set_index("origin_id",verify_integrity=True)
        test=meta.fold_id.ge(0)
        if set(meta.loc[test,"origin_id"]).issubset(flat.index):
            for key in ["p_flat","p_flat_recent"]:
                risk=meta.origin_id.map(flat[key]).to_numpy()
                assert np.isfinite(risk[test]).all()
                upgrades[key.removeprefix("p_")]=risk
    return upgrades


def ledger():
    wanted = ["origin_id", "date", "utc_date", "symbol", "signal_ns", "side", "scale", "family",
              "mid", "entry_ns", "exit_ns", "exit_reason", "long", "short", "follow", "fixed_slot",
              "x_spread","x_contracts_per_dollar","x_effort_change","x_late_flow"]
    d = pd.read_parquet(OLD/"data/opportunities.parquet", columns=wanted)
    features = pd.read_parquet(OLD/"features/features.parquet",
                               columns=["origin_id","session_bucket","o_day_vwap_dist"])
    d = d[d.fixed_slot].merge(features, on="origin_id", validate="1:1")
    h = pd.read_parquet(PATHS, columns=["origin_id","net_base","entry_mid","entry_price","flip_ns","support_end_ns",
                      "exit_base_ns","first_15","maturity_15_ns","complete_15","path_class30"])
    d = d.merge(h,on="origin_id",validate="1:1")
    old = pd.read_parquet(OLD/"walkforward/decisions.parquet", columns=["origin_id","p_reverse_CT","take_CT","period"])
    d = d.merge(old, on="origin_id", how="left", validate="1:1").rename(columns={"period":"ct_period"})
    d["base"] = "Re" + (100*d.scale).astype(int).astype(str) + "/" + d.family.str[-1]
    d["priority"] = d.base.map({"Re500/3":0,"Re500/2":1,"Re200/3":2,"Re200/2":3})
    d = d.sort_values(["signal_ns","priority","origin_id"],kind="stable").reset_index(drop=True)
    d["common"] = fixed_queue(d)
    d["week"] = as_week(d.date)
    d["opp"] = np.where(d.side.eq(1),d.short,d.long)
    hit = d.first_15.isin(["up","down"])
    d["y_reach"] = hit.astype(float).where(hit | d.complete_15)
    d["y_follow"] = (((d.first_15=="up") & d.side.eq(1)) | ((d.first_15=="down") & d.side.eq(-1))).astype(float).where(hit)
    # A prior implementation sealed the old event by trigger at min(reverse,15min).
    d["y_break"] = d.exit_reason.eq("reverse").astype(float).where(d.exit_reason.ne("unknown"))
    d["cash_side"] = np.sign(d.follow-d.opp)
    d["y_cash_side"] = d.cash_side.eq(1).astype(float).where(d.cash_side.isin([-1,1]))
    d["after_exit"] = d.maturity_15_ns.gt(d.exit_ns).where(hit & d.exit_ns.ge(0))
    np.testing.assert_allclose(d.follow,d.net_base,equal_nan=True)
    np.testing.assert_allclose(np.where(d.side.eq(1),d.long,d.short), d.follow, equal_nan=True)
    np.testing.assert_array_equal(d.exit_ns,d.exit_base_ns)
    assert (d.long.isna()==d.short.isna()).all()
    assert (d.loc[d.long.notna(),"long"]+d.loc[d.long.notna(),"short"]<0).all()
    assert d.origin_id.is_unique and len(d)==48203
    clock = d[d.common]
    previous_free = np.where(clock.exit_ns.ge(0),clock.exit_ns,clock.signal_ns+901*NS)[:-1]
    assert (clock.signal_ns.to_numpy()[1:]>=previous_free).all()
    return d[d.date.between(FIRST,LAST)].reset_index(drop=True)


def oracle(g):
    cash = g.follow.to_numpy()
    inv = g.opp.to_numpy()
    hit = g.y_follow.notna().to_numpy()
    correct = g.y_follow.eq(1).to_numpy()
    known = np.isfinite(cash)
    cf = np.where(correct,cash,inv)
    direction_better = (cf>=np.where(correct,inv,cash)) & hit & known
    strict = hit & known & (cash!=inv)
    rows = []
    for name, keep in [
        ("all",np.ones(len(g),bool)),("hit",hit),("hit_before_close",hit & g.after_exit.eq(False).to_numpy()),
        ("hit_after_close",hit & g.after_exit.eq(True).to_numpy()),("none_by_15",g.y_reach.eq(0).to_numpy()),
        ("censored_first", g.y_reach.isna().to_numpy())
    ]:
        paired = known & keep
        comparable = keep & strict
        with_direction = paired & hit
        rows.append(dict(condition=name,slots=int(keep.sum()),known=int(paired.sum()),hit_known=int(with_direction.sum()),
                positive_fraction_if_perfect_direction=(cf[with_direction]>0).mean() if with_direction.any() else np.nan,
                geometry_direction_better_cash=direction_better[comparable].mean() if comparable.any() else np.nan,
                equal_side_cash=(paired & (cash==inv)).sum(),
                mechanical_net=cash[paired].sum(),perfect_first_when_hit_else_follow=np.where(hit,cf,cash)[paired].sum(),
                perfect_first_when_hit_else_skip=cf[with_direction].sum(),
                hindsight_best_cash=np.maximum.reduce([cash[paired],inv[paired],np.zeros(paired.sum())]).sum()))
    return rows


def main():
    d=ledger()
    d.to_parquet(HERE/"ledger.parquet",index=False)
    q=[]
    for a,g in [("common",d[d.common]),*d.groupby("base")]:
        for week,h in [("overall",g),*g.groupby("week")]:
            q.extend({"account":a,"week":week,**r} for r in oracle(h))
    pd.DataFrame(q).to_csv(HERE/"geometry_vs_cash.csv",index=False)
    counts=d.groupby("week").agg(offers=("origin_id","size"),days=("date","nunique"),common=("common","sum"))
    calendar=pd.date_range(FIRST,LAST,freq="W-MON").strftime("%Y-%m-%d")
    counts=counts.reindex(calendar, fill_value=0)
    counts.index.name="week"
    counts.to_csv(HERE/"calendar.csv")
    check={"fixed_slots_full_archive":48203,"test_rows":len(d),"common_test_rows":int(d.common.sum()),
           "weeks_calendar":len(calendar),"weeks_with_signals":int(counts.offers.gt(0).sum()),
           "masked_first":int(d.y_reach.isna().sum()),"masked_money":int(d.follow.isna().sum()),
           "test_first":d.date.min(),"test_last":d.date.max(),"last_week_partial":True}
    (HERE/"ledger_verification.json").write_text(json.dumps(check,indent=2),encoding="utf-8")
    print(check)


if __name__=="__main__": main()
