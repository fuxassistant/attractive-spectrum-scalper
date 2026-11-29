"""Separate scenario for an already submitted filter exit when its native BBO support disappears."""
import json

import numpy as np
import pandas as pd

from audit import DELAY, MARKET, NS, OUT, bounds, queue, read_quotes

DEST=OUT/"sensitivity"


def main():
    d=pd.read_parquet(OUT/"gc_only.parquet").sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    base=d.scale.eq(5)&d.prior_seconds.gt(900)
    masks={
        "archive_behavior":base & (np.searchsorted([.3,1.],d.x_spread.astype("float32"))==1),
        "strict":base & d.x_spread_nano.between(300_000_000,NS,inclusive="right"),
    }
    occupied={name:queue(d,mask) for name,mask in masks.items()}
    missing=d[d.origin_id.isin(set.union(*(set(ids) for ids in occupied.values()))) & d.hold_cash.isna()]
    assert len(missing)==1
    o=next(missing.itertuples())
    assert o.entry_known and o.hold_trigger_ns>=o.entry_ns and o.hold_exit_ns==-1
    lo,hi=bounds(o.date)
    raw=MARKET/o.utc_date
    route=json.loads((raw/"market_receipt.json").read_text())
    assert route["symbol"]==o.symbol
    t,b,a,bsize,asize,valid,epoch=read_quotes(raw,lo,hi,["available_ns","bid_nano","ask_nano","bid_size","ask_size","valid","epoch"])
    due=o.hold_trigger_ns+DELAY
    first=t.searchsorted(due,side="left")
    executable=valid & (b>0) & (a>b) & (bsize>=1) & (asize>=1)
    asof=t.searchsorted(due,side="right")-1
    assert not executable[asof] and o.support_end_ns<due
    after=np.flatnonzero(executable[first:])
    if not len(after):
        raise ValueError("Restored BBO absent before session end")
    pos=first+after[0]
    actual=int(t[pos])
    ix=t.searchsorted(o.entry_ns,side="right")-1
    paid=a[ix] if o.side==1 else b[ix]
    liq=b if o.side==1 else a
    recovery_cash=o.side*(liq[pos]-paid)/NS
    trig=t.searchsorted(o.hold_trigger_ns,side="right")-1
    before=executable[t.searchsorted(o.support_end_ns,"right"):pos]
    assert not before.any() and t[trig]==o.hold_trigger_ns
    ref=dict(date=o.date,origin_id=o.origin_id,symbol=o.symbol,side=o.side,route=route["route"],
             entry_ns=o.entry_ns,paid=paid/NS,trigger_ns=o.hold_trigger_ns,
             trigger_bid=b[trig]/NS,trigger_ask=a[trig]/NS,trigger_mark=o.side*(liq[trig]-paid)/NS,
             support_end_ns=o.support_end_ns,scheduled_fill_ns=due,valid_bbo_asof_due=bool(executable[asof]),
             invalid_bbo_publications_after_deadline_before_return=int(pos-first),
             restored_ns=actual,restored_bid=b[pos]/NS,restored_ask=a[pos]/NS,
             restored_bid_size=int(bsize[pos]),restored_ask_size=int(asize[pos]),
             source_epoch_before=int(epoch[trig]),source_epoch_after=int(epoch[pos]),
             overdue_seconds=(actual-due)/NS,additional_fees=0.,scenario_cash=float(recovery_cash))
    scenario=d.copy()
    scenario.loc[scenario.origin_id.eq(o.origin_id),"hold_exit_ns"]=actual
    scenario.loc[scenario.origin_id.eq(o.origin_id),"hold_cash"]=recovery_cash
    rows=[]
    for name,mask in masks.items():
        accepted=queue(scenario,mask)
        ledger=scenario[scenario.origin_id.isin(accepted)].copy()
        assert len(accepted)==len(ledger) and ledger.hold_cash.notna().all()
        sums=ledger.groupby("date").hold_cash.sum()
        waived_deadline=o.entry_ns+900*NS+DELAY
        freed=int((mask & d.signal_ns.between(actual,waived_deadline,inclusive="left")).sum())
        row=dict(policy=name,requests=int(mask.sum()),trades=len(accepted),known=len(ledger),
                 added=sorted(set(accepted)-set(occupied[name])),removed=sorted(set(occupied[name])-set(accepted)),
                 original_sum_known=round(d[d.origin_id.isin(occupied[name])].hold_cash.sum(),5),
                 recovered_position_cash=round(float(recovery_cash),5),intervening_requests=freed,
                 scenario_total=round(float(sums.sum()),5),best_date=sums.idxmax(),
                 scenario_without_best_date=round(float(sums.sum()-sums.max()),5),
                 scenario_without_best_two_trades=round(float(sums.sum()-ledger.hold_cash.nlargest(2).sum()),5))
        rows.append(row)
        ledger["sensitivity_changed"]=ledger.origin_id.eq(o.origin_id)
        ledger["remaining_unknown"]=ledger.hold_cash.isna()
        DEST.mkdir(exist_ok=True)
        ledger[["origin_id","date","signal_ns","side","entry_ns","hold_exit_ns","hold_cash",
                "sensitivity_changed","remaining_unknown"]].to_parquet(DEST/(name+"_ledger.parquet"),index=False)
    (DEST/"receipt.json").write_text(json.dumps(dict(scope="GC-only conditional transport sensitivity",
        quote=ref,accounts=rows),indent=2),encoding="utf-8")
    print(rows)


if __name__=="__main__":
    main()
