"""Exact midpoint-move, entry/exit spread toll, and fee attribution on fixed observed GC fills."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from experiments.amplitude_oracle_v1 import episodes
from experiments.amplitude_oracle_v1.run import sha256
from .build import write_json


def make(study,date):
    src=study/"days"/date
    o=pd.read_parquet(src/"origins.parquet")
    e=pd.read_parquet(src/"entries.parquet",columns=["origin_id","entry_id","entry_mode","side","entry_status"])
    y=pd.read_parquet(src/"outcomes.parquet")
    # Read only two previously specified, paired exit methods. Their native prices and fees are in the original contract.
    y=y[y.policy_id.isin([0,2])].merge(e,on=["entry_id","origin_id"],validate="many_to_one")
    ann=[c for c in o.columns if c in ["decision_ns","origin_id","spread","width","position_frac","iterations",
         "center_crossings","low_visits","high_visits","low_visit_age_s","high_visit_age_s","outside_fraction",
         "low_edge_fraction","high_edge_fraction","center_shift_frac","width_change_frac","low_shift_frac",
         "high_shift_frac","path_efficiency"] or c.startswith("minutes_from_slot_")]
    f=y.merge(o[ann],on="origin_id",validate="many_to_one")
    day=episodes.load_native(date)
    z=f.status.eq(1)
    start=(f.loc[z,"decision_ns"]+f.loc[z,"entry_offset_ns"]).to_numpy(np.int64)
    end=(f.loc[z,"decision_ns"]+f.loc[z,"exit_offset_ns"]).to_numpy(np.int64)
    i=np.searchsorted(day.t_ns,start,side="right")-1;j=np.searchsorted(day.t_ns,end,side="right")-1
    if not ((day.segment[i]==day.segment[j])&(day.segment[i]>=0)).all():raise ValueError("Unsupported native pair")
    bid,ask=day.bid,day.ask;s=f.loc[z,"side"].to_numpy()
    if not np.allclose(np.where(s==1,ask[i],bid[i]),f.loc[z,"entry_price"],atol=1e-8,rtol=0):
        raise ValueError("Entry mismatch")
    if not np.allclose(np.where(s==1,bid[j],ask[j]),f.loc[z,"exit_price"],atol=1e-8,rtol=0):
        raise ValueError("Exit mismatch")
    f["mid_move"]=np.nan;f["entry_toll"]=np.nan;f["exit_toll"]=np.nan;f["fee"]=np.nan
    f.loc[z,"mid_move"]=s*((bid[j]+ask[j])-(bid[i]+ask[i]))/2
    f.loc[z,"entry_toll"]=(ask[i]-bid[i])/2;f.loc[z,"exit_toll"]=(ask[j]-bid[j])/2
    f.loc[z,"fee"]=.30
    f.loc[f.status.isin([0,3]),["net","mid_move","entry_toll","exit_toll","fee"]]=0.
    error=(f.net-f.mid_move+f.entry_toll+f.exit_toll+f.fee).abs().max()
    if error>1e-7:raise ValueError("Net price-change identity failed")
    f["nearest"]=f.side.eq(np.where(f.position_frac<=.5,1,-1))
    f["inset_dist"]=np.where(f.side.eq(1),f.position_frac,1.-f.position_frac)
    f["width_spread"]=f.width/f.spread
    return f


def build(study,out):
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    dates=json.loads((study/"protocol.json").read_text())["dates"]
    f=pd.concat([make(study,d) for d in dates],ignore_index=True)
    f.to_parquet(out/"attribution.parquet",index=False,compression="zstd")
    f["period"]=np.where(f.date<"2026-03-01","development","evaluation")
    f["width_cost_band"]=pd.cut(f.width_spread,[-np.inf,2,4,8,16,np.inf],labels=["<=2","2–4","4–8","8–16",">16"])
    f["unknown"]=f.status.eq(2);f["known_fill"]=f.status.eq(1)
    filters=f[f.nearest & f.entry_mode.eq("return")]
    blocks=[]
    for col in ["width_cost_band","side"]:
        z=filters.groupby(["period","policy_id",col],observed=True)
        block=z.agg(attempts=("entry_id","size"),known_fill=("known_fill","sum"),unknown=("unknown","sum"),
                    mid_move=("mid_move","sum"),entry_toll=("entry_toll","sum"),exit_toll=("exit_toll","sum"),
                    fee=("fee","sum"),net=("net","sum")).reset_index().rename(columns={col:"bin"})
        blocks.append(block.assign(split=col))
    pd.concat(blocks).to_csv(out/"cost_profile.csv",index=False)
    simple=filters.groupby(["period","policy_id"]).agg(attempts=("entry_id","size"),
                  known_fill=("known_fill","sum"),unknown=("unknown","sum"),mid_move=("mid_move","sum"),
                  entry_toll=("entry_toll","sum"),exit_toll=("exit_toll","sum"),fee=("fee","sum"),net=("net","sum"))
    simple.to_csv(out/"mechanical_accounts.csv")
    write_json(out/"receipt.json",dict(dates=dates,rows=len(f),source=sha256(Path(__file__)),
                  parent=sha256(study/"receipt.json"),table=sha256(out/"attribution.parquet"),
                  definition="Fixed realized entry/exit timestamps. Gross midpoint shift minus both half-spreads minus full fee equals realized net; another fill mechanism would also change those timestamps."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();build(a.study,a.out)
