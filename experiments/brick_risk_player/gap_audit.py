"""Trace the missing account exit to the original September DBN and price the age sensitivity."""
import json
import numpy as np
import pandas as pd
from spectrum.core.vendor.glbx_dbn import GlbxZipMboSource
from experiments.small_take_player.inputs import ROOT,book,folder
from experiments.small_take_player.context import main_hours
from .build import OUT,frames
from .paths import NS,LAT


def alternative_account(day,q,requests):
    t=q.available_ns.to_numpy()
    b=q.bid_nano.to_numpy()//LAT;a=q.ask_nano.to_numpy()//LAT
    valid=q.valid.to_numpy()&(a>b)&(b>0)&q.bid_size.gt(0).to_numpy()&q.ask_size.gt(0).to_numpy()
    epoch=q.epoch.to_numpy()
    bell=main_hours(day)[1]
    net=0.;n=missing=0;occupied=-1
    for row in requests.sort_values(["signal_ns","priority","bank","id"]).itertuples():
        if row.signal_ns<occupied:continue
        n+=1
        deadline=min(row.entry_ns+5400*NS,bell-LAT)
        j,i=t.searchsorted([row.signal_ns,row.entry_ns],"right")-1
        k=t.searchsorted(deadline+LAT,"right")
        paid=a[i] if row.side>0 else b[i]
        v=row.side*((b if row.side>0 else a)[i:k]-paid)
        peak=np.maximum.accumulate(v)
        touched=np.flatnonzero(v<=np.where(peak>=20,peak-20,np.where(peak>=10,-20,-40)))
        trigger=min(deadline,max(row.entry_ns,t[i+touched[0]])) if len(touched) else deadline
        due=trigger+LAT;end=t.searchsorted(due,"right")-1
        known=(j>=0 and due<=t[-1] and valid[j:end+1].all() and np.all(epoch[j:end+1]==epoch[j]) and
               np.all(np.diff(t[j:end+1])<=30*NS) and due-t[end]<=30*NS and
               row.signal_ns-t[j]<=30*NS and row.entry_ns-t[i]<=30*NS)
        if known:
            net+=v[end-i]/10;occupied=due
        else:
            missing+=1;occupied=deadline+LAT
    return dict(n=n,unknown=missing,net_known=round(net,3))


def main(dest=OUT):
    ledger=pd.read_parquet(dest/"ledger.parquet")
    missed=ledger[(ledger.policy=="full")&(ledger.arm=="trail4")&ledger.cash.isna()]
    report=[]
    for r in missed.itertuples():
        q=book(r.day)
        t=q.available_ns.to_numpy()
        block=frames(r.day)
        x=block[(block.bank==r.bank)&(block.id==r.id)&(block.relative==r.relative)].iloc[0]
        start=t.searchsorted(x.entry_ns,"right")-1
        deadline=min(x.entry_ns+5400*NS,main_hours(r.day)[1]-LAT)
        end=t.searchsorted(deadline+LAT,"right")
        k=start+1+np.flatnonzero(np.diff(t[start:end])>15*NS)[0]
        lo,hi=int(t[k-1]),int(t[k])
        src=json.loads((folder(r.day)/"market_receipt.json").read_text())
        reader=GlbxZipMboSource(ROOT/src["archive"],src["member"])
        left=right=None;all_n=route_n=0;inside=[]
        for page in reader:
            tt=page["ts_recv"]
            all_n+=int(np.sum((tt>lo)&(tt<hi)))
            pub,ins,ch=src["route"]
            rows=page[(page["publisher_id"]==pub)&(page["instrument_id"]==ins)&(page["channel_id"]==ch)]
            stamps=rows["ts_recv"]
            route_n+=int(np.sum((stamps>lo)&(stamps<hi)))
            for event in rows[(stamps>lo)&(stamps<hi)]:
                inside.append(dict(time=int(event["ts_recv"]),seq=int(event["sequence"]),
                                   flags=int(event["flags"]),action=event["action"].decode()))
            for bound,which in ((lo,"l"),(hi,"r")):
                ix=rows[stamps==bound]
                if len(ix):
                    rec=ix[-1] if which=="l" else ix[0]
                    detail=dict(seq=int(rec["sequence"]),flags=int(rec["flags"]),action=rec["action"].decode())
                    if which=="l":left=detail
                    else:right=detail
        assert reader.compressed_sha256==src["sha256"] and left and right
        # Independent raw quote path with a 30-second continuity/age scenario.
        # Require every interval before execution to meet the wider scenario's own rule.
        bid=q.bid_nano.to_numpy()//LAT;ask=q.ask_nano.to_numpy()//LAT
        paid=ask[start] if r.side==1 else bid[start]
        v=r.side*((bid if r.side==1 else ask)[start:end]-paid)
        peak=np.maximum.accumulate(v)
        floors=np.where(peak>=20,peak-20,np.where(peak>=10,-20,-40))
        hits=np.flatnonzero(v<=floors)
        trigger=min(deadline,int(t[start+hits[0]])) if len(hits) else deadline
        due=trigger+LAT;j=t.searchsorted(due,"right")-1
        max_gap=np.diff(t[start:j+1]).max()/NS
        okay=(q.valid.iloc[start:j+1].all() and q.epoch.iloc[start:j+1].nunique()==1
              and q.bid_size.iloc[start:j+1].min()>0 and q.ask_size.iloc[start:j+1].min()>0
              and max_gap<=30 and due-t[j]<=30*NS and due<=t[-1])
        cash=v[j-start]/10 if okay else None
        decisions=pd.read_parquet(dest/"decisions.parquet")
        summary=alternative_account(r.day,q,decisions[decisions.day.eq(r.day)&decisions.request_full])
        report.append(dict(day=r.day,id=r.id,from_ns=lo,to_ns=hi,gap_s=(hi-lo)/NS,route_inside=route_n,inside=inside,
            all_instruments_inside=all_n,left=left,right=right,sha256=reader.compressed_sha256,
            max_gap_until_sensitivity_exit=float(max_gap),cash_30s=cash,exit_30s_ns=int(due) if okay else None,
            account_30s=summary))
    (dest/"gap_audit.json").write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--venue",action="store_true")
    main(OUT/"venue_model" if ap.parse_args().venue else OUT)
