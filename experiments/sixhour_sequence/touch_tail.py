"""Inspect native quotes at the two largest 3-dollar hold-vs-close losses, at exact nanoseconds."""
import json

import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,index_at
from .dataset import OUT


def run():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h=pd.read_parquet(OUT/"touch_hold_ledger.parquet").query("radius==3 and kind4==1")
    h=h.assign(increment=h.pnlH-h.pnl4).nsmallest(2,"increment")
    p=pd.read_parquet(OUT/"touch_races.parquet").query("anchor=='edge' and radius==3").set_index("id")
    rows=[];cases=[]
    figure,axes=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    for x,ax in zip(h.itertuples(),axes):
        r=p.loc[x.id];raw,t,b,a,segment=tape(x.day)
        def quote(name,stamp):
            i=index_at(raw,t,segment,int(stamp))
            if i<0:raise ValueError("Unobserved quote at selected time")
            bid=b[i]/10.;ask=a[i]/10.
            rows.append(dict(id=x.id,day=x.day,stage=name,stamp=stamp,
                utc=str(pd.Timestamp(stamp,tz="UTC")),bid=bid,ask=ask,spread=ask-bid,segment=int(segment[i]),
                age_ms=(stamp-raw[raw.searchsorted(stamp,"right")-1])/1e6))
            return bid,ask
        origin=quote("origin signal",x.signal)
        original=quote("origin fill",x.signal+LAT)
        contact=quote("first contact",int(r.signal))
        closed=quote("original close",x.end4)
        for offset in [0,5,20,50,80,100,250]:
            quote("cross + "+str(offset)+"ms",int(r.cross)+offset*1_000_000)
        final=quote("extended exit",int(r.end))
        short=x.side<0
        old=original[0]-closed[1] if short else closed[0]-original[1]
        new=original[0]-final[1] if short else final[0]-original[1]
        np.testing.assert_allclose([old,new],[x.pnl4,x.pnlH],atol=1e-8)
        cases.append(dict(id=x.id,symbol=x.symbol,event=x.clock,side=x.side,return_gain=old,after_extension=new,
                          incremental=new-old,entry_spread=origin[1]-origin[0],contact_spread=contact[1]-contact[0],
                          trigger_to_exit_ms=(int(r.end)-int(r.cross))/1e6))
        j=t.searchsorted(int(r.cross)-100_000_000,"left");k=t.searchsorted(int(r.cross)+250_000_000,"right")
        ms=(t[j:k]-int(r.cross))/1e6
        bid=b[j:k]/10.;ask=a[j:k]/10.
        ax.fill_between(ms,bid,ask,step="post",color="#a8b9cf",alpha=.35,lw=0)
        ax.step(ms,bid,where="post",lw=.85,color="#47739d",label="Bid")
        ax.step(ms,ask,where="post",lw=.85,color="#a76536",label="Ask")
        ax.axvline(0,ls="--",color="#454545",lw=1)
        ax.axvline(100,ls=":",color="#9a4148",lw=1)
        ax.scatter([100],[final[1] if short else final[0]],s=48,color="#9a4148",zorder=5,label="Исполнимая сторона выхода")
        ax.set_title(f"{x.day} · {x.symbol} · "+("закрытие продажи" if short else "закрытие покупки"))
        ax.set_xlabel("Миллисекунды от пересечения ценовой границы")
        ax.set_ylabel("USD за унцию")
        ax.ticklabel_format(axis="y",style="plain",useOffset=False)
        ax.legend(fontsize=8);ax.grid(alpha=.2)
    pd.DataFrame(rows).to_csv(OUT/"touch_tail_quotes.csv",index=False)
    (OUT/"touch_tail_cases.json").write_text(json.dumps(cases,indent=2),encoding="utf8")
    figure.suptitle("Изменение исполнимой цены за задержку закрытия",fontsize=13)
    figure.savefig(OUT/"touch_tail_quotes.png",dpi=140)
    plt.close(figure)


if __name__=="__main__":run()
