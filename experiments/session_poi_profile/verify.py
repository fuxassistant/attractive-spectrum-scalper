import json
import numpy as np
import pandas as pd
from .build import OUT, BASE, PHASES
from .study import historical_features


def run():
    e=pd.read_parquet(OUT/"episodes.parquet")
    parent=pd.read_parquet(BASE/"events.parquet").query("bank=='clock'").set_index("event_id")
    first=e[e.n==1]
    for stage,column in [("touch","touch_ns"),("leave","depart_ns")]:
        sub=first[first.stage==stage].set_index("origin")
        assert np.array_equal(parent.loc[sub.index,column],sub.ns)
        expected=parent[(parent[column]>=0)&(parent[column]+100_000_000<parent.deadline_ns)]
        assert set(sub.index)==set(expected.index)
    mag=pd.read_parquet(OUT/"magnitudes.parquet")
    e=e.merge(mag,on="id",validate="one_to_one")
    h=e[e.stage=="leave"].copy()
    h["revisit"]=h.returned.where(h.returned>=0)
    next_touch=e[e.stage=="touch"][["origin","n","ns"]].copy()
    next_touch["n"]-=1
    h=h.merge(next_touch.rename(columns={"ns":"following_touch"}),on=["origin","n"],how="left",validate="one_to_one")
    # An arrival within the last transit window before the close cannot start another trade.
    assert h.loc[h.following_touch.notna(),"revisit"].eq(1).all()
    h["minutes_to_next"]=(h.following_touch-h.ns)/60e9
    h["group"]=pd.cut(h.n,[0,1,2,5,np.inf],labels=["first","second","3-5","6+"])
    recurrence=h.groupby(["split","group"],observed=True).agg(origins=("id","size"),known=("revisit","count"),
        revisits=("revisit","sum"),rate=("revisit","mean"),depth4=("depth4","mean"),
        median_minutes_on_return=("minutes_to_next","median"),median_time_available=("remaining","median"))
    recurrence.to_csv(OUT/"recurrence.csv")
    state=pd.read_parquet(OUT/"known_states.parquet")
    for index,phase in enumerate(PHASES):
        hidden=[name+"_"+component for name in PHASES[index:] for component in ("move","range","eff")]
        assert state.loc[state.phase.eq(phase),hidden].isna().all().all()
    for field in ("ns","delay_sig","delay_end","wide_end","add_end"):
        assert pd.api.types.is_integer_dtype(state[field].dtype)
    group=state[(state.day==state[state.split=="test"].day.iloc[10])&(state.stage=="leave")].copy()
    cutoff=int(group.ns.median())
    poison=group.copy()
    for c in ["fade","push"]:
        poison.loc[poison[c+"_end"]>=cutoff,c]=1e8
    a,b=[historical_features(g) for g in (group,poison)]
    for c in ("h15_fade","h60_push","n60_fade","loss2","gain2","memory_age_min","prior_phase_push"):
        np.testing.assert_allclose(a.loc[a.ns<=cutoff,c],b.loc[b.ns<=cutoff,c],equal_nan=True)
    d=pd.read_csv(OUT/"daily.csv")
    known=d[(d.split=="test")&(d.scope=="all")].pivot(index=["day","stage"],columns="policy",values="cash")
    result=[]
    for stage,g in known.groupby(level="stage"):
        p=g[["fade","push"]].dropna()
        result.append(dict(stage=stage,known_days=len(p),both_nonpositive=int((p.max(axis=1)<=0).sum()),
            only_fade=int(((p.fade>0)&(p.push<=0)).sum()),only_push=int(((p.push>0)&(p.fade<=0)).sum()),
            both_profitable=int((p.min(axis=1)>0).sum()),hindsight_max_wait=p.max(axis=1).clip(lower=0).sum()))
    pd.DataFrame(result).to_csv(OUT/"hindsight_days.csv",index=False)
    ledger=pd.read_parquet(OUT/"test_ledger.parquet")
    for _,g in ledger.groupby(["scope","stage","policy","day"]):
        p=g.sort_values(["signal","id"])
        assert (p.signal.to_numpy()[1:]>=p.end.to_numpy()[:-1]).all()
    receipt=dict(episodes=len(e),dates=e.day.nunique(),first_encounters_checked=len(first),
        stages=list(PHASES),actual_feedback_cutoff=cutoff,feedback_prefix_rows=int((group.ns<=cutoff).sum()),
        ledgers_checked=len(ledger),next_touch_matches=int(h.following_touch.notna().sum()),
        current_and_future_session_fields_masked=len(state))
    (OUT/"verification.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


if __name__=="__main__":
    run()
