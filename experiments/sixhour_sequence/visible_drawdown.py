"""Five ex-ante selected September paths and the price of enduring their eventual return."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .dataset import OUT,NS
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,index_at


def run():
    f=pd.read_parquet(OUT/"forward_all_rows.parquet")
    g=f[f.n.eq(1)&f.remain.gt(4)&f.remain.le(8)&f.minutes.gt(90)].sort_values("signal")
    assert len(g)==5
    fig,axes=plt.subplots(3,2,figsize=(10,8.1),sharey=False,layout="constrained")
    rows=[]
    for ax,r in zip(axes.flat,g.itertuples()):
        raw,t,b,a,seg=tape(r.day)
        j=index_at(raw,t,seg,r.signal+LAT);last=index_at(raw,t,seg,r.end_inf)
        assert 0<=j<=last and seg[j]==seg[last] and r.kind_inf==1
        paid=(a[j] if r.side==1 else b[j])/10
        clock=np.maximum(t[j:last+1],r.signal+LAT)
        minute=(clock-r.signal)/60/NS
        liq=(b[j:last+1] if r.side==1 else a[j:last+1])/10
        pnl=r.side*(liq-paid)
        ax.plot(minute,pnl,color="#315776",lw=.7)
        ax.axhline(0,color="#707070",ls=":",lw=.65)
        ax.axhline(-4,color="#bc5353",ls="--",lw=.9)
        ax.scatter([(r.end4-r.signal)/60/NS],[r.pnl4],s=37,marker="x",lw=2,color="#a52e3a",zorder=4)
        ax.scatter([(r.end_inf-r.signal)/60/NS],[r.pnl_inf],s=29,color="#1c9463",zorder=4)
        when=pd.Timestamp(r.signal,unit="ns",tz="UTC").strftime("%d.%m  %H:%M UTC")
        ax.set_title(f"{when}  ·  {'LONG' if r.side==1 else 'SHORT'}  ·  до цели {r.remain:.2f}",
                     fontsize=10,loc="left")
        ax.set_xlabel("Минуты от сигнала",fontsize=8);ax.set_ylabel("USD/oz",fontsize=8)
        ax.grid(alpha=.14);ax.spines[["right","top"]].set_visible(False)
        rows.append(dict(id=r.id,day=r.day,side=r.side,remain=r.remain,known_minutes=r.minutes,
                         stop_cash=r.pnl4,cash_at_contact=r.pnl_inf,worst_mark=pnl.min(),
                         minutes_to_stop=(r.end4-r.signal)/60/NS,minutes_to_contact=(r.end_inf-r.signal)/60/NS))
    axes.flat[-1].axis("off")
    axes.flat[-1].text(.02,.97,"×  Фактический выход по стопу 4\n●  Выход после касания цели\n\n"
                     "Линия показывает стоимость немедленного\nзакрытия одной унции по нативной стороне.\n"
                     "Точки учитывают 100 мс задержки заявки.\nДополнительная комиссия равна нулю.",
                     transform=axes.flat[-1].transAxes,va="top",fontsize=10,linespacing=1.5)
    fig.suptitle("Как пять возвратов к POI прошли через стоп",fontsize=17,fontweight="bold")
    fig.savefig(OUT/"five_drawdowns.png",dpi=145);plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT/"five_drawdowns.csv",index=False)


if __name__=="__main__":run()
