"""Calendar bounds and paired dates for the GRU's GC head, including entirely missing sessions."""
from pathlib import Path

import numpy as np
import pandas as pd

from .coverage import bounds
from .legacy import RESULT
from .legacy_gc import DEST
from .legacy_native_margin import PERIODS


def summarize():
    reference=pd.read_parquet(RESULT/"seed31_oneway0.1/realized_days.parquet")
    all_dates=pd.DatetimeIndex(reference.loc[reference.model.eq("enriched_adaptive"),"day"].unique()).sort_values()
    rows=[]; comparisons=[]
    for folder in sorted(DEST.glob("*_oneway*")):
        for file in sorted(folder.glob("*_days.csv")):
            df=pd.read_csv(file,parse_dates=["day"])
            if "arm" not in df or "net" not in df or df.empty:
                continue
            known=df.pivot(index="day",columns="arm",values="net")
            priced=df.pivot(index="day",columns="arm",values="quoted")
            orders=df.pivot(index="day",columns="arm",values="orders")
            method=file.name.removesuffix("_days.csv")
            for split,a,b in PERIODS:
                expected=all_dates[(all_dates>=a)&(all_dates<=b)]
                if not len(expected):
                    continue
                for source,data in (("strict",known),("quoted",priced)):
                    values=data.reindex(expected)
                    if values.dropna(how="all").empty:
                        continue
                    for arm in values:
                        daily=values[arm]
                        groups=daily.groupby(daily.index.to_period("W-SUN"))
                        w=groups.sum().where(groups.count()==groups.size())
                        lo,hi=bounds(w.to_numpy())
                        rows.append(dict(model=folder.name,mechanics=method,split=split,coverage=source,
                            arm=arm,expected_days=len(expected),known_days=daily.count(),observed_dates=int(expected.isin(known.index).sum()),
                            known_cash=daily.sum(min_count=1),calendar_weeks=len(w),known_weeks=w.count(),
                            known_week_median=w.median(),calendar_median_lower=lo,calendar_median_upper=hi,
                            at_least_two_known=int(((orders[arm].reindex(expected)>=2)&daily.notna()).sum())))
                        if arm=="no_margin":
                            continue
                        pair=values[[arm,"no_margin"]].dropna()
                        delta=pair[arm]-pair.no_margin
                        joint=values[[arm,"no_margin"]].where(values[[arm,"no_margin"]].notna().all(axis=1),axis=0)
                        pg=joint.groupby(joint.index.to_period("W-SUN"))
                        matched=pg.sum().where(pg.count().eq(pg.size(),axis=0))
                        week_gain=joint[arm]-joint.no_margin
                        g=week_gain.groupby(week_gain.index.to_period("W-SUN"))
                        pw=g.sum().where(g.count()==g.size())
                        pl,ph=bounds(pw.to_numpy())
                        comparisons.append(dict(model=folder.name,mechanics=method,split=split,coverage=source,
                            arm=arm,paired_days=len(pair),expected_days=len(expected),arm_cash=pair[arm].sum(min_count=1),
                            parent_cash=pair.no_margin.sum(min_count=1),gain=delta.sum(min_count=1),day_wins=int((delta>0).sum()),
                            paired_weeks=pw.count(),week_gain_median=pw.dropna().median() if pw.notna().any() else np.nan,
                            paired_arm_week_median=matched[arm].dropna().median() if matched[arm].notna().any() else np.nan,
                            paired_parent_week_median=matched.no_margin.dropna().median() if matched.no_margin.notna().any() else np.nan,
                            lower=pl,upper=ph))
    pd.DataFrame(rows).to_csv(DEST/"calendar_bounds.csv",index=False)
    pd.DataFrame(comparisons).to_csv(DEST/"calendar_paired.csv",index=False)


if __name__=="__main__":
    summarize()
