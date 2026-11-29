"""Measure displayed depth cost at the actual order clocks of sealed historical spot decisions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import orjson
import pandas as pd

from .build import sha256, write_json
from .spot_depth_tape import DATES, PRICE_SCALE, SOURCE, VisibleBook

VOLUMES=(1,5,10)


def avg_price(levels,units,buy):
    remaining=units*100
    cost=0
    for price,raw_size in sorted(levels.items(),reverse=not buy):
        take=min(remaining,raw_size)
        cost+=take*price;remaining-=take
        if not remaining:return cost/(units*100*PRICE_SCALE)
    return np.nan


def run(outcomes,source_quotes,policy,out):
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"protocol.json",dict(source=sha256(Path(__file__)),prior_ledger=sha256(outcomes/"ledger.parquet"),
        original_policy_seal=sha256(policy/"seal.json"),sizes=VOLUMES,
        contract="Static clock/depth incidence only. Previously sealed choices, trigger times, exits and 0.20 USD/oz additional fee unchanged. Walk visible positive-size levels. Both legs must have sufficient displayed liquidity."))
    df=pd.read_parquet(outcomes/"ledger.parquet")
    trades=df[df.complete&df.role.isin(["hard","fast","forced","random_forced"])].copy()
    trades["open_ns"]=trades.stamp+trades.entry.astype(np.int64)
    trades["close_ns"]=trades.stamp+trades.exit.astype(np.int64)
    req=np.sort(np.unique(trades[["open_ns","close_ns"]].to_numpy().ravel()))
    expected=pd.read_csv(source_quotes/"source_audit.csv").set_index("partition")
    book=VisibleBook();prior_conn=prior_seq=logical=-1;anchor=False;ix=0;table=[]
    def save_row(ts):
        bb,aa,bs,az=book.top()
        if not anchor or not bb or bb>=aa:raise AssertionError("Sealed complete fill uses an invalid displayed book")
        record=dict(clock=int(ts),bid=bb/PRICE_SCALE,ask=aa/PRICE_SCALE,bid_units=bs/100,ask_units=az/100)
        for n in VOLUMES:
            record[f"buy_{n}"]=avg_price(book.asks,n,True);record[f"sell_{n}"]=avg_price(book.bids,n,False)
        table.append(record)
    for date in DATES:
        dig=hashlib.sha256()
        with (SOURCE/("date="+date)/"raw_depth_events.ndjsonl").open("rb") as f:
            for line in f:
                dig.update(line);rec=orjson.loads(line)
                new=rec["new_quotes_raw"];deleted=rec["deleted_quote_ids_raw"]
                ts=max(logical,rec["collector_recv_ns"])
                while ix<len(req) and req[ix]<ts:
                    save_row(req[ix]);ix+=1
                conn,seq=rec["connection_seq"],rec["event_seq"]
                if conn!=prior_conn or seq!=prior_seq+1:book=VisibleBook();anchor=False
                if not anchor and not deleted and any(q["bid"] and q["size"]>0 for q in new) and any(q["ask"] and q["size"]>0 for q in new):
                    book=VisibleBook();anchor=True
                book.apply(new,deleted);prior_seq=seq;prior_conn=conn;logical=ts
        if dig.hexdigest()!=expected.loc[date,"raw_sha"]:raise ValueError("Changed native stream")
    if ix!=len(req):raise AssertionError("A requested clock lies past the physical recording")
    prices=pd.DataFrame(table).set_index("clock");prices.to_parquet(out/"books_at_execution.parquet")
    p=prices.loc[trades.open_ns];e=prices.loc[trades.close_ns];s=trades.side.to_numpy()
    top_in=np.where(s==1,p.ask,p.bid);top_out=np.where(s==1,e.bid,e.ask)
    if not np.allclose((top_out-top_in)*s-.20,trades.net,rtol=0,atol=2e-7):
        raise AssertionError("Native displayed best prices disagree with initial simulated cash")
    rows=[]
    for n in VOLUMES:
        cost_in=s*(np.where(s==1,p[f"buy_{n}"],p[f"sell_{n}"])-top_in)
        cost_out=s*(top_out-np.where(s==1,e[f"sell_{n}"],e[f"buy_{n}"]))
        frame=trades[["date","stamp","phase","role","net"]].copy()
        frame["units"]=n;frame["entry_depth_cost"]=cost_in;frame["exit_depth_cost"]=cost_out
        frame["depth_net"]=frame.net-cost_in-cost_out;frame["unknown_size"]=frame.depth_net.isna()
        frame["full_top"]=np.isclose(cost_in+cost_out,0.,atol=1e-9)
        frame["comparable_top"]=frame.net.where(~frame.unknown_size,0.)
        if np.any((cost_in[np.isfinite(cost_in)] < -1e-7)) or np.any((cost_out[np.isfinite(cost_out)] < -1e-7)):
            raise AssertionError("Walking depth improved on displayed best")
        rows.append(frame)
    result=pd.concat(rows);result.to_parquet(out/"cash_by_size.parquet",index=False)
    summary=result.groupby(["role","phase","units"],as_index=False).agg(
        topside_trades=("net","size"),all_top=("full_top","sum"),unsupported=("unknown_size","sum"),net_on_common_top=("comparable_top","sum"),
        net_at_volume=("depth_net","sum"),mean_entry_impact=("entry_depth_cost","mean"),mean_exit_impact=("exit_depth_cost","mean"))
    summary.to_csv(out/"size_summary.csv",index=False)
    write_json(out/"receipt.json",dict(clocks=len(prices),sealed_role_rows=len(trades),summary=sha256(out/"size_summary.csv")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("outcomes","source_quotes","policy","out"):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.outcomes,a.source_quotes,a.policy,a.out)
