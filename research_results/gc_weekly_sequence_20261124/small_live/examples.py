"""Two observed fill-anchored paths with visible available and executable prices."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from delayed import HERE,NS,raw


def select(d):
    known=d.f.notna()&d.fold_id.ge(0)&d.scale.eq(.5)&d.x_spread.le(.6)&d.f.between(-4,-.2)
    duration=(d.exit_ns-d.entry_ns)/NS
    known &= duration.between(3,22)
    bins=[known&d.gap_fill.le(0)&d.dir.eq(1),known&d.gap_fill.gt(.1)&d.dir.eq(0)]
    examples=[]
    for subset in bins:
        z=d[subset].sort_values(["signal_ns","priority"])
        examples.append(z.iloc[len(z)//2])
    return examples


def main():
    d=pd.read_parquet(HERE/"delayed_marks.parquet")
    prices=pd.read_parquet(HERE/"tp_marks.parquet")
    d=d.merge(prices,on="origin_id",validate="one_to_one")
    hit=pd.read_parquet(HERE.parent/"small_bricks/meta.parquet",columns=["origin_id","maturity_15_ns"])
    d=d.merge(hit,on="origin_id",validate="one_to_one")
    rows=select(d)
    cat=raw.replay.source_catalog()
    fig,axes=plt.subplots(1,2,figsize=(12.4,4.8))
    fig.subplots_adjust(left=.075,bottom=.27,top=.73,right=.98,wspace=.24)
    fig.text(.035,.91,"Первое касание во время жизни позиции",weight="bold",size=18,color="#172633")
    fig.text(.035,.835,"GC · Re50 · положительная вертикаль — по направлению подтверждённых кирпичей",size=10,color="#4a5b64")
    colors=["#136d63","#a74f3e"]
    receipts=[]
    for j,(ax,r) in enumerate(zip(axes,rows)):
        start=int(r.signal_ns-.45*NS);end=int(r.exit_ns+.28*NS)
        q=pq.read_table(Path(cat[r.utc_date][0]["market"])/"quotes.parquet",columns=["available_ns","bid_nano","ask_nano"],
            filters=[("available_ns",">=",start),("available_ns","<=",end)]).to_pandas().drop_duplicates("available_ns",keep="last")
        lattice=r.mid-r.side*r.stretch*r.scale
        t=(q.available_ns-r.signal_ns)/NS
        bid=(q.bid_nano/NS-lattice)*r.side/r.scale
        ask=(q.ask_nano/NS-lattice)*r.side/r.scale
        mid=(bid+ask)/2
        anchor=r.gap_fill
        ax.fill_between(t,np.minimum(bid,ask),np.maximum(bid,ask),step="post",color="#8c9ea5",alpha=.22)
        ax.step(t,mid,where="post",color="#344e60",lw=.85)
        ax.axhline(anchor+2,color=colors[0],ls="--",lw=1)
        ax.axhline(anchor-2,color=colors[1],ls="--",lw=1)
        ax.axhline(0,color="#7e8b92",ls=":",lw=.9)
        ax.axvline(0,color="#798287",lw=.9)
        tr=(r.flip_ns-r.signal_ns)/NS
        ax.axvline(tr,color="#8e5064",ls=":",lw=1.25)
        first=(r.maturity_15_ns-r.signal_ns)/NS
        fidx=q.available_ns.searchsorted(r.maturity_15_ns,side="right")-1
        ax.scatter(first,mid.iloc[fidx],color=colors[j],s=45,zorder=5)
        if j==1:
            lead=(r.flip_ns-r.maturity_15_ns)/10**6
            ax.annotate(f"На {lead:.2f} мс до разворота".replace(".",","),
                        (first,mid.iloc[fidx]),xytext=(-144,17),textcoords="offset points",
                        fontsize=8,color=colors[j],arrowprops=dict(arrowstyle="-",color=colors[j],lw=.7))
        ax.scatter(.1,anchor,marker="D",color="#434551",s=30,zorder=5)
        ax.text(.02,.97,f"{r.date} · зазор {anchor:+.2f} Re".replace(".",","),transform=ax.transAxes,
                va="top",fontsize=9,bbox=dict(facecolor="white",alpha=.85,edgecolor="none"))
        ax.set_title(["Касание по механике","Касание против механики"][j],fontsize=12,loc="left")
        ax.set_xlabel("Секунды от торгового сигнала")
        ax.spines[["top","right"]].set_visible(False)
        ax.set_ylabel("От уровня кирпича, Re")
        receipts.append(dict(origin_id=r.origin_id,date=r.date,scale=r.scale,side=r.side,stretch=r.stretch,
            gap_at_fill=anchor,first=r.dir,time_to_touch=first,actual_flip_s=tr,
            mark_follow=r.f,mark_inverse=r.i,mark_follow_favorable_TP=r.orig_f,mark_inverse_favorable_TP=r.orig_i))
    fig.text(.075,.11,"Ромб — mid при входе. Точка — первый контакт. Штриховые линии — границы ±2Re, полоса — исполнимый спред.",fontsize=9,color="#455862")
    fig.text(.075,.055,"Вертикальный пунктир — встречный кирпич. Оба примера взяты из середины своих заранее описанных групп.",fontsize=9,color="#455862")
    fig.savefig(HERE/"actual_paths.png",dpi=150)
    plt.close(fig)
    pd.DataFrame(receipts).to_csv(HERE/"examples.csv",index=False)


if __name__=="__main__":main()
