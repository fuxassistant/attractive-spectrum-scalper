"""A native bid/ask example plus the released account at the four measured delays."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from ledger import HERE, RESEARCH, NS
from release_latency import DELAYS_MS


def main():
    data = pd.read_parquet(HERE/"release_latency_offers.parquet")
    elapsed = (data.flip_ns-data.signal_ns)/10**6
    cases = data[data.used_100 & elapsed.between(100,500,inclusive="right")]
    assert len(cases)==1
    row = cases.iloc[0]
    sys.path.insert(0,str(RESEARCH/"gc_renko100_20261123/data"))
    import build as raw
    path = Path(raw.replay.source_catalog()[row.utc_date][0]["market"])/"quotes.parquet"
    raw_tape = pq.read_table(path,columns=["available_ns","bid_nano","ask_nano"],
                       filters=[("available_ns",">=",int(row.signal_ns-80*10**6)),
                                ("available_ns","<=",int(row.signal_ns+1080*10**6))]).to_pandas()
    tape = raw_tape.drop_duplicates("available_ns",keep="last")
    time = (tape.available_ns-row.signal_ns)/10**6
    base = row.mid
    fig,(a,b) = plt.subplots(1,2,figsize=(12,4.4),gridspec_kw={"width_ratios":[1.35,1]})
    fig.subplots_adjust(left=.075,right=.98,top=.72,bottom=.2,wspace=.27)
    fig.text(.045,.92,"Сколько стоит задержка исполнения",size=19,weight="bold",color="#172633")
    fig.text(.045,.835,"GC · исполнимые bid и ask из MBO · нулевая дополнительная комиссия",size=10,color="#485965")
    a.step(time,tape.ask_nano/NS-base,where="post",color="#936747",lw=1,label="Ask")
    a.step(time,tape.bid_nano/NS-base,where="post",color="#587a8d",lw=1,label="Bid")
    a.axvline(0,lw=.9,ls="--",color="#38444b")
    a.axvline((row.flip_ns-row.signal_ns)/10**6,lw=1,ls=":",color="#934c42",label="Встречный кирпич")
    colors = ["#168173","#7555a8","#c38119","#394f56"]
    for ms,color in zip(DELAYS_MS,colors):
        entry = (row[f"entry_{ms}"]-row.signal_ns)/10**6
        close = (row[f"close_{ms}"]-row.signal_ns)/10**6
        y1,y2 = row[f"px_in_{ms}"]-base,row[f"px_out_{ms}"]-base
        a.plot([entry,close],[y1,y2],color=color,ls="--",lw=.85,alpha=.8)
        a.scatter([entry],[y1],marker="^",s=47,color=color,zorder=5)
        a.scatter([close],[y2],marker="x",s=47,color=color,zorder=5)
    a.set(title="Одна покупка, 5 ноября 2025",xlabel="Миллисекунды от публикации сигнала",
          ylabel="Цена относительно mid на сигнале, USD/oz",xlim=(-60,1060))
    a.legend(loc="best",fontsize=8,frameon=True)
    results=pd.read_csv(HERE/"release_latency.csv")
    r=results[results.account.eq("own_release")].set_index("latency_ms").loc[list(DELAYS_MS)]
    b.axhline(0,color="#4a535d",lw=.8)
    b.bar(np.arange(4),r.total,color=colors,width=.64)
    b.set_xticks(np.arange(4),[f"{x} мс" for x in DELAYS_MS])
    b.set(title="Все сделки при свободном капитале",ylabel="Суммарный результат, USD/oz",ylim=(-27,103))
    for i,v in enumerate(r.total):
        b.text(i,v+(2 if v>0 else -2),f"{v:+.1f}".replace(".",","),ha="center",va="bottom" if v>0 else "top",fontsize=10)
    fig.text(.076,.045,"▲ Вход по ask       × Выход по bid       Цвета соответствуют задержкам справа",fontsize=9,color="#495962")
    for axis in (a,b):
        axis.spines[["top","right"]].set_visible(False)
        axis.tick_params(labelsize=8)
    fig.savefig(HERE/"release_latency.png",dpi=155,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
