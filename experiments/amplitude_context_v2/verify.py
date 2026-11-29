"""Validate the trade paths and report the incremental economics of taking another wall."""
import numpy as np
import pandas as pd
from .context import OUT
from experiments.amplitude_player_v1.account import cohort_dates


def run():
    trades = pd.read_parquet(OUT/"trades.parquet")
    book = pd.read_parquet(OUT/"corridors.parquet")
    assert not book.duplicated(["role","episode_id"]).any()
    t = trades.query("role=='day_vwap_active_alt_managed'").sort_values(["episode_id","decision"]).copy()
    g = t.groupby("episode_id")
    t["leg"] = g.cumcount()+1
    later = t.leg>1
    assert (t.side[later]==-g.side.shift()[later]).all()
    assert (t.decision[later]>g.exit.shift()[later]).all()
    assert (t.exit<=t.episode_id+120).all()
    single = trades.query("role=='day_vwap_active_one_managed'").sort_values("episode_id")
    assert np.array_equal(t.loc[~later,"event_id"],single.event_id)
    assert np.allclose(t.loc[~later,"net"],single.net)
    ref = book.query("role=='day_vwap_active_alt_managed'").set_index("episode_id")
    assert np.allclose(ref.net,t.groupby("episode_id").net.sum().reindex(ref.index,fill_value=0))
    t["date"] = pd.to_datetime(t.episode_id,unit="m",utc=True).dt.strftime("%Y-%m-%d")
    cohorts = cohort_dates()
    cohorts["q1"] = set(pd.bdate_range("2026-01-01","2026-03-31").strftime("%Y-%m-%d"))
    for year in ("2024","2025"):
        cohorts[year] = set(t.loc[t.date.str.startswith(year),"date"])
    rows = []
    for cohort,dates in cohorts.items():
        for phase,mask in [("first",~later),("repeat",later)]:
            part = t[t.date.isin(dates)&mask]
            rows.append(dict(cohort=cohort,phase=phase,trades=len(part),long=(part.side==1).sum(),
                             short=(part.side==-1).sum(),gross=part.gross.sum(),cost=.50*len(part),
                             net=part.net.sum(),strict=part.strict.sum(),favorable=part.favorable.sum()))
    pd.DataFrame(rows).to_csv(OUT/"legs.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=="__main__":
    run()
