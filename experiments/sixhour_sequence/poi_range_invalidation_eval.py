"""Separate damage to future closed cycles, changes in residuals, and newly available pairs."""
import numpy as np
import pandas as pd
from .dataset import OUT
from .evaluate import select_account,weekly_view
from .robust_summary import adjacent_bootstrap


def run():
    f=pd.read_parquet(OUT/"poi_range_invalidation.parquet")
    result=[];days_table=[];parts=[]
    for (stage,method,multiple),raw in f.groupby(["stage","method","multiple"]):
        calendar=raw[["day","split"]].drop_duplicates().set_index("day").sort_index()
        for gate,g in [("all",raw),("both_q75",raw[raw.score.gt(raw.gate)])]:
            base= g.assign(pnlX=g.base_cash,endX=g.base_end)
            original,old=select_account(base,calendar.index,"X")
            new,new_days=select_account(g,calendar.index,"X")
            material=original[["id","day"]].merge(g,on=["id","day"],validate="one_to_one")
            for split,subcal in [("all",calendar),*list(calendar.groupby("split"))]:
                d=old.loc[subcal.index].join(new_days.loc[subcal.index],lsuffix="_base",rsuffix="_new")
                known=d.dropna(subset=["cash_base","cash_new"]).index
                compared=material[material.day.isin(known)].dropna(subset=["base_cash","pnlX"])
                base_p=original[original.day.isin(known)]
                new_p=new[new.day.isin(known)]
                locked=compared[compared.reason.eq("outside")]
                for kind,mask in [("would_complete",locked.base_status.eq(2)),("would_expire_single",locked.base_status.eq(1))]:
                    h=locked[mask]
                    parts.append(dict(stage=stage,method=method,multiple=multiple,gate=gate,split=split,
                        original_outcome=kind,count=len(h),original_net=h.base_cash.sum(),stopped_net=h.pnlX.sum(),
                        paired_change=(h.pnlX-h.base_cash).sum(),improved=(h.pnlX>h.base_cash+1e-8).sum(),
                        worsened=(h.pnlX<h.base_cash-1e-8).sum(),saved_worst=h.base_cash.min(),
                        stopped_worst=h.pnlX.min()))
                w0=weekly_view(pd.DataFrame(dict(cash=d.cash_base.where(d.index.isin(known)),orders=d.orders_base)))
                w1=weekly_view(pd.DataFrame(dict(cash=d.cash_new.where(d.index.isin(known)),orders=d.orders_new)))
                valid=w0[w0.full_calendar].cash.dropna().index.intersection(w1[w1.full_calendar].cash.dropna().index)
                week_pair=np.column_stack([w1.loc[valid,"cash"],w0.loc[valid,"cash"]])
                uncertainty=adjacent_bootstrap(week_pair,valid.start_time)
                pick=set(base_p.id)&set(new_p.id)
                resumed=set(new_p.id)-set(base_p.id)
                lost=set(base_p.id)-set(new_p.id)
                paired=(new_p.set_index("id").cash-base_p.set_index("id").cash).loc[sorted(pick)].sum()
                gain=d.loc[known,"cash_new"].sum()-d.loc[known,"cash_base"].sum()
                additional=new_p.loc[new_p.id.isin(resumed),"cash"].sum()
                foregone=base_p.loc[base_p.id.isin(lost),"cash"].sum()
                np.testing.assert_allclose(gain,paired+additional-foregone,atol=1e-6)
                result.append(dict(stage=stage,method=method,multiple=multiple,gate=gate,split=split,
                    dates=len(d),common_days=len(known),base_known=d.cash_base.count(),new_known=d.cash_new.count(),
                    recovered_unknown=(d.cash_base.isna()&d.cash_new.notna()).sum(),
                    newly_unknown=(d.cash_base.notna()&d.cash_new.isna()).sum(),base_cash=d.loc[known,"cash_base"].sum(),
                    new_cash=d.loc[known,"cash_new"].sum(),gain=gain,
                    same_original_offer_gain=(compared.pnlX-compared.base_cash).sum(),
                    stops_on_old_book=len(locked),cancel_races_on_old_book=compared.reason.eq("other_filled_during_cancel").sum(),
                    stopped_future_completions=locked.base_status.eq(2).sum(),
                    stopped_future_single=locked.base_status.eq(1).sum(),base_pairs=d.orders_base.sum(),new_pairs=d.orders_new.sum(),
                    common_pair_change=paired,new_slot_count=len(resumed),new_slot_net=additional,
                    lost_slot_count=len(lost),lost_slot_net=foregone,weeks=len(valid),
                    base_week=w0.loc[valid,"cash"].median(),new_week=w1.loc[valid,"cash"].median(),
                    base_positive_weeks=w0.loc[valid,"cash"].gt(1e-8).sum(),
                    new_positive_weeks=w1.loc[valid,"cash"].gt(1e-8).sum(),
                    paired_weekly_gain_median=(w1.loc[valid,"cash"]-w0.loc[valid,"cash"]).median(),
                    weekly_median_change_lo=uncertainty.get("lo",np.nan),
                    weekly_median_change_hi=uncertainty.get("hi",np.nan),
                    base_worst_week=w0.loc[valid,"cash"].min(),new_worst_week=w1.loc[valid,"cash"].min()))
                if split=="all":
                    days_table.append(d.reset_index().assign(stage=stage,method=method,multiple=multiple,gate=gate))
    pd.DataFrame(result).to_csv(OUT/"poi_range_invalidation_accounts.csv",index=False)
    pd.DataFrame(parts).to_csv(OUT/"poi_range_invalidation_parts.csv",index=False)
    pd.concat(days_table,ignore_index=True).to_parquet(OUT/"poi_range_invalidation_days.parquet",index=False)


if __name__=="__main__":run()
