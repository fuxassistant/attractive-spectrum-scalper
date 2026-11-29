"""One intervention at first -2; basket TP8/SL4 and original absolute timer."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.poi_persistence.depth import reconstruct
from spectrum.core.vendor.glbx_dbn import GlbxZipMboSource
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parents[2]/"research_results"
D=R/"frozen_entry_filter"
OUT=D/"market_crosscheck"
NS=10**9
L=NS//10

def depth(day,g,arrays):
    t,b,a,bs,az=arrays
    mask=np.zeros(len(t),bool)
    for o in g.itertuples():
        mask[t.searchsorted(o.entry_ns,"right")-1:t.searchsorted(min(o.support_end_ns,o.entry_ns+900*NS+L),"right")]=True
    ix=np.flatnonzero(mask&(b>0)&(a>b))
    info=json.loads((R/"poi_stall_transfer/map"/day/"market_receipt.json").read_text())
    chunks=[]
    for raw in GlbxZipMboSource(R.parent/info["archive"],info["member"]):
        pub_id,inst,channel=info["route"]
        z=raw[(raw["instrument_id"]==inst)&(raw["channel_id"]==channel)&(raw["publisher_id"]==pub_id)&(raw["ts_recv"]<=t[ix[-1]])]
        if len(z):chunks.append(z)
        if raw["ts_recv"][-1]>t[ix[-1]]:break
    raw=np.concatenate(chunks);del chunks
    ends=np.flatnonzero(raw["flags"]&128)
    pub=raw["ts_recv"][ends]
    ords=ends[pub.searchsorted(t[ix],"right")-1]
    np.testing.assert_array_equal(raw["ts_recv"][ords],t[ix])
    bb,aa=reconstruct(raw["action"].view("u1"),raw["side"].view("u1"),raw["price"],raw["size"],raw["order_id"].astype("int64"),ords,b[ix],a[ix],bs[ix],az[ix])
    assert (bb>0).all() and (aa>0).all()
    bx=b.copy();ax=a.copy();bx[ix]=bb;ax[ix]=aa
    return bx,ax

def simulate(o,book,examples):
    t,b,a,bs,ass,b2,a2=book
    e=o.entry_ns
    limit=e+900*NS
    end=o.support_end_ns
    sign=o.side
    i=t.searchsorted(e,"right")-1
    if not o.entry_known:
        return {k:(np.nan,-1,False) for k in ("hold","close","add","flip")}
    paid=a[i] if sign==1 else b[i]
    k=t.searchsorted(min(limit,end),"right")
    tx=np.r_[e,t[i+1:k]]
    liq=b if sign==1 else a
    other=a if sign==1 else b
    mark=sign*(liq[i:k]-paid)/NS
    result={k:(o.hold_cash,o.hold_exit_ns,False) for k in ("hold","close","add","flip")}
    hits=np.flatnonzero(mark<=-2)
    if not len(hits):return result
    j=hits[0]
    due=int(tx[j])+L
    if due>=limit or (o.hold_trigger_ns>=0 and o.hold_trigger_ns<=due):return result
    if due>end:
        for act in ("close","add","flip"):result[act]=(np.nan,-1,True)
        return result
    h=t.searchsorted(due,"right")-1
    examples["asof_ns"]=int(tx[j])
    examples["at_mid"]=(a[i+j]+b[i+j])/(2*NS)
    cash=sign*(liq[h]-paid)/NS
    result["close"]=(cash,due,True)
    pos=t.searchsorted(min(limit,end),"right")
    ts=np.r_[due,t[h+1:pos]]
    for act in ["add","flip"]:
        qty=2 if act=="add" else 1
        direction=sign if act=="add" else -sign
        sell=(b2 if direction==1 else a2) if act=="add" else (b if direction==1 else a)
        size=bs if direction==1 else ass
        entrysize=(ass if sign==1 else bs) if act=="add" else (bs if sign==1 else ass)
        flip_px=(b2 if sign==1 else a2)[h]
        def pnl(px):
            if act=="add":return sign*((px-paid)+(px-other[h]))/NS
            return sign*(2*flip_px-paid-px)/NS
        marks=pnl(sell[h:pos])
        hit=np.flatnonzero((marks<=-4)|(marks>=8))
        trigger=int(ts[hit[0]]) if len(hit) else limit
        exit_ns=trigger+L
        f=t.searchsorted(exit_ns,"right")-1
        ok=exit_ns<=end
        result[act]=(pnl(sell[f]) if ok else np.nan,exit_ns if ok else -1,True)
        if o.origin_id==examples.get("id") and ok:
            stop=min(pos,f+1)
            examples[act]=(np.r_[tx[:j+1],ts[:stop-h]],np.r_[mark[:j+1],marks[:stop-h]])
            examples["decision"]=tx[j]
            examples["prefix"]=(tx[:j+1],mark[:j+1])
    return result

def main():
    records=[]
    candles=pd.read_parquet(OUT/"gc_trade_m1.parquet")
    candles["pv"]=candles.volume*candles.trade_vwap
    for period,src in [("previous","control_gc_only"),("later","gc_only")]:
        d=pd.read_parquet(D/(src+".parquet"))
        d=d[d.scale.eq(5)&d.prior_seconds.gt(900)&d.x_spread_nano.between(300000000,NS)]
        for day,g in d.groupby("utc_date"):
            book=pd.read_parquet(R/"poi_stall_transfer/map"/day/"quotes.parquet").drop_duplicates("available_ns",keep="last")
            arrays=[book[c].to_numpy() for c in ["available_ns","bid_nano","ask_nano","bid_size","ask_size"]]
            arrays.extend(depth(day,g,arrays))
            for o in g.itertuples():
                ex={"id":o.origin_id} if period=="later" and "sample" not in locals() else {}
                res=simulate(o,arrays,ex)
                choice="hold"
                if "asof_ns" in ex:
                    now=pd.Timestamp(ex["asof_ns"],unit="ns",tz="UTC")
                    day0=now.normalize()
                    prev=day0-pd.offsets.BDay(1)
                    old=candles[(candles.index>=prev)&(candles.index<prev+pd.Timedelta(days=1))]
                    cur=candles[(candles.index>=day0)&(candles.index<now.floor("min"))]
                    if len(old) and len(cur):
                        references=[c.pv.sum()/c.volume.sum() for c in (old,cur)]
                        alignment=o.side*(ex["at_mid"]-np.array(references))
                        if (alignment>0).all():choice="add"
                        elif (alignment<0).all():choice="flip"
                res["vwap"]=res[choice]
                if "add" in ex and "flip" in ex:
                    sample=ex
                    fig,axes=plt.subplots(1,2,figsize=(10,3.3))
                    for ax,keys in zip(axes,[["prefix"],["add","flip"]]):
                        for key in keys:
                            t,p=ex[key]
                            ax.step((t-ex["decision"])/NS,p,where="post",label=key)
                        ax.axvline(0,color="grey");ax.legend();ax.set_xlabel("Секунды от решения")
                    axes[0].set_title("До первого −2");axes[1].set_title("Выплата серии после действия")
                    axes[0].set_ylabel("USD/oz");fig.tight_layout();fig.savefig(OUT/"series_case.png");plt.close(fig)
                for act,(money,exit_ns,used) in res.items():
                    records.append(dict(period=period,date=o.date,origin_id=o.origin_id,signal=o.signal_ns,
                                        priority=o.priority,act=act,cash=money,exit=exit_ns,used=used,
                                        choice=choice if act=="vwap" else act))
    frame=pd.DataFrame(records).sort_values(["signal","priority","origin_id"])
    frame.to_parquet(OUT/"series_offers.parquet",index=False)
    led=[]
    for _,g in frame.groupby(["period","act"]):
        free=-1
        for o in g.itertuples():
            if o.signal<free:continue
            led.append(o._asdict())
            free=o.exit if o.exit>=0 else o.signal+900*NS+2*L
    led=pd.DataFrame(led)
    led.to_csv(OUT/"series_trades.csv",index=False)
    clean=led.groupby(["period","date"]).cash.apply(lambda s:s.notna().all())
    led["clean"]=[clean.loc[p,d] for p,d in zip(led.period,led.date)]
    for title,g in [("observed",led),("common dates",led[led.clean])]:
        print(title,g.groupby(["period","act"]).cash.agg(["size","count","sum"]).round(2))

if __name__=="__main__":main()
