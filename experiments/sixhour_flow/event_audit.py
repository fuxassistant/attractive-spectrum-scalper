"""Rebuild decision-time features and the dollar brick from prefix-only native data."""
import json
import numpy as np
import pandas as pd
from spectrum.features.renko import _crossings
from experiments.small_take_player.inputs import book,folder
from .features import OUT,NS,trades_source
from .organizer import features,book_state,DEST


def run():
    results=[]
    for day in ("2025-10-01","2026-06-08","2026-07-21","2026-09-02"):
        f=pd.read_parquet(DEST/(day+".parquet")).sort_values("decision_ns")
        selected=f.iloc[[len(f)//3,2*len(f)//3]]
        d=folder(day)
        br=pd.read_parquet(d/"bricks.parquet").query("sc==100").reset_index(drop=True)
        sec=pd.read_parquet(d/"seconds.parquet")
        tr=pd.read_parquet(trades_source(day))
        q=book(day)
        qt=q.available_ns.to_numpy()
        bb=q.bid_nano.to_numpy(); aa=q.ask_nano.to_numpy(); ep=q.epoch.to_numpy()
        good=q.valid.to_numpy()&(bb>0)&(aa>bb)
        breaks=np.flatnonzero(np.r_[True,(np.diff(qt)>15*NS)|(np.diff(ep)!=0)|~good[1:]|~good[:-1]])
        for r in selected.itertuples():
            now=r.decision_ns
            i=qt.searchsorted(now,"right")-1
            assert qt[i]==now
            left=breaks[breaks.searchsorted(i,"right")-1]
            assert good[left:i+1].all()
            native_mid=(bb[left:i+1]+aa[left:i+1])//2
            ix=np.r_[0,np.flatnonzero(native_mid[1:]!=native_mid[:-1])+1]
            closes=_crossings(native_mid[ix],NS,2)[:-1]
            index,_,px,direction,_,batch=closes[-1]
            assert direction==r.side and batch==r.batch and qt[left+ix[index]]==now
            bs=br[br.t<=now]
            assert px/NS==bs.px.iat[-1]
            z=sec[sec.t<=now]
            pr=tr[tr.ts_recv<=now]
            sign=pr.side.map({65:-1.,66:1.,78:0.}).fillna(0.).to_numpy()
            qcut=q.iloc[:i+1]
            s={key:z[key].iat[-1] for key in ("vw300","vwlon","sd300")}
            s.update(bid=bb[i]/NS,ask=aa[i]/NS)
            x=features(day,len(bs)-1,len(z)-1,tuple(bs[key].to_numpy() for key in ("t","di","batch","seg")),
                       s,z.t.to_numpy(),(z.bid+z.ask).to_numpy()/2,(z.ask-z.bid).to_numpy(),
                       (pr.ts_recv.to_numpy(),pr.price.to_numpy(),pr["size"].to_numpy(),sign),
                       now,(aa[i]+bb[i])/2/NS,direction)
            x.update(book_state(qcut,qt[:i+1],now,direction))
            for k,v in x.items():
                assert np.isclose(v,getattr(r,k),equal_nan=True), (day,k,v,getattr(r,k))
            results.append(dict(day=day,decision_ns=now,native_prefix_last_ns=int(qt[i]),
                                last_trade_ns=int(pr.ts_recv.iat[-1]),side=int(direction),
                                brick_close=float(px/NS),compared_columns=len(x)))
    (OUT/"event_prefix_audit.json").write_text(json.dumps(results,indent=2),encoding="utf8")
    print("audited",len(results))


if __name__=="__main__":
    run()
