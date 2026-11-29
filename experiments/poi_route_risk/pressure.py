"""Additional diagnostic: local executed pressure, zone history and displayed size."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from .learn import KEY,groups,split,reg,pin,interval
from .prepare import OUT,TAPE,ROOT,NS,catalog


def local_prints(rows):
    tape = pd.read_parquet(TAPE/(rows.date.iat[0]+".parquet"),columns=["ts_recv","price","size","side"])
    ts,price,qty,ag = (tape[k].to_numpy() for k in ("ts_recv","price","size","side"))
    records = []
    for r in rows.itertuples():
        end = ts.searchsorted(r.decision_ns,side="right")
        out = dict(decision_ns=r.decision_ns,side=r.side)
        for w in (300,1800):
            start = ts.searchsorted(r.decision_ns-w*NS,side="right")
            band = abs(price[start:end]-r.zone)<=.5
            size = qty[start:end][band]
            side = ag[start:end][band]
            vol = size.sum()
            buy,sell = size[side==66].sum(),size[side==65].sum()
            local = price[start:end][band]
            out[f"volume{w}"] = vol
            out[f"volume_share{w}"] = vol/max(1,qty[start:end].sum())
            out[f"aggressor{w}"] = r.side*(buy-sell)/(buy+sell) if buy+sell else np.nan
            out[f"progress{w}"] = r.side*(local[-1]-local[0]) if len(local)>=2 else np.nan
            out[f"imbalance_abs{w}"] = abs(buy-sell)
        records.append(out)
    return records


def capacity(x,p,records):
    decisions = pd.read_parquet(OUT/"decisions.parquet").query("policy=='joint_favorable'")
    selected = decisions[KEY+["width"]].merge(x[KEY+["date"]],on=KEY).merge(p,on=KEY)
    priced = []
    for day,rows in selected.groupby("date"):
        a = rows[rows.entry_ns>=0]
        times = np.unique(a[["entry_ns","base_exit_ns","wide_exit_ns"]].to_numpy().ravel())
        times = times[times>=0]
        if not len(times):
            continue
        source = ROOT/"market"/records[day]["key"]/"quotes.parquet"
        q = pq.read_table(source,columns=["available_ns","bid_nano","ask_nano","bid_size","ask_size"],
                          filters=[("available_ns","in",times.tolist())]).to_pandas()
        q = q.drop_duplicates("available_ns",keep="last").set_index("available_ns")
        for r in a.itertuples():
            ex = r.wide_exit_ns if r.width==2 else r.base_exit_ns
            if ex<0:
                continue
            px = r.wide_exit_px if r.width==2 else r.base_exit_px
            s1,s2 = ("ask","bid") if r.side==1 else ("bid","ask")
            assert abs(q.at[r.entry_ns,s1+"_nano"]/NS-r.entry_px)<1e-8
            assert abs(q.at[ex,s2+"_nano"]/NS-px)<1e-8
            priced.append(dict(date=day,decision_ns=r.decision_ns,side=r.side,
                               entry_size=q.at[r.entry_ns,s1+"_size"],exit_size=q.at[ex,s2+"_size"]))
    result = pd.DataFrame(priced)
    result.to_csv(OUT/"displayed_depth.csv",index=False)


def main():
    x = pd.read_parquet(OUT/"routes.parquet")
    p = pd.read_parquet(OUT/"paths.parquet").query("h==60")
    records = {r["date"]:r for r in catalog()}
    capacity(x,p,records)
    data = []
    for _,rows in x.groupby("date",sort=False):
        data.extend(local_prints(rows))
    local = pd.DataFrame(data)
    local.to_parquet(OUT/"zone_pressure.parquet",index=False)
    y = x.merge(local,on=KEY,validate="one_to_one").merge(p,on=KEY,validate="one_to_one")
    train,cal,test = split(y)
    risk = pd.read_parquet(OUT/"risk_predictions.parquet").set_index(KEY)
    benchmark = risk.loc[pd.MultiIndex.from_frame(y.loc[test,KEY])]
    base = groups(x)["full"]
    quality = [k for k in x if "_child_newq_" in k]
    tape_cols = [k for k in local if k not in KEY]
    extra = {"new_poi_quality":quality,"zone_prints":tape_cols,"both":quality+tape_cols}
    forecasts = y.loc[test,KEY].copy()
    stats = []
    for metric,q,tag in (("pre_mae",.8,"pre_mae80"),("mfe",.5,"mfe50")):
        valid = y[metric].notna()
        actual = y.loc[test,metric].to_numpy()
        for tier,more in extra.items():
            cols = base+more
            fit = reg(q).fit(y.loc[train&valid,cols],y.loc[train&valid,metric])
            shift = np.quantile(y.loc[cal&valid,metric]-fit.predict(y.loc[cal&valid,cols]),q)
            pred = np.maximum(0,fit.predict(y.loc[test,cols])+shift)
            forecasts[tier+"_"+tag] = pred
            change = pin(actual,pred,q)-pin(actual,benchmark[tag].to_numpy(),q)
            lo,hi = interval(change,y.date[test])
            stats.append(dict(tier=tier,metric=metric,q=q,delta_loss=np.nanmean(change),ci_lo=lo,ci_hi=hi))
    forecasts.to_parquet(OUT/"extended_forecasts.parquet",index=False)
    pd.DataFrame(stats).to_csv(OUT/"pressure_increment.csv",index=False)
    held = y[test&y.touch.notna()].copy()
    ba,ra = held.src_break_age.fillna(np.inf),held.src_reject_age.fillna(np.inf)
    held["last_interaction"] = np.select([ba<ra,ra<ba],["break","reject"],default="unobserved")
    held["new_levels"] = np.where(ba<ra,held.src_break_child_new_levels,held.src_reject_child_new_levels)
    held["in_route_direction"] = np.where(ba<ra,held.src_break_side,held.src_reject_side)
    held["formed_new"] = held.new_levels.gt(0)
    held["clean_R"] = held.touch.eq(1)&(held.pre_mae<=held.g_risk)
    held.groupby(["last_interaction","in_route_direction","formed_new"],dropna=False).agg(
        routes=("side","size"),days=("date","nunique"),target_hit=("touch","mean"),clean_R=("clean_R","mean"),
        pre_mae_median=("pre_mae","median"),room_median=("g_reward","median")
    ).reset_index().to_csv(OUT/"zone_life.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
