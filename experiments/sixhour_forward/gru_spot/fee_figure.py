"""Display how the two cost-conditioned value heads respond on identical states."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .fee_context import OUT


def run():
    fig,(left,right)=plt.subplots(1,2,figsize=(10.8,4.5),layout="constrained",gridspec_kw={"width_ratios":[1.1,1]})
    bounds=[]
    for idx,(seed,color) in enumerate(((31,"#165a72"),(73,"#ac4833"))):
        path=OUT/f"feecontext_seed{seed}_oneway0.225"
        s=pd.read_parquet(path/"flat_advantages.parquet").query("reference16 and observable_eligible")
        d=np.sort((s.cost_025_best-s.cost_020_best).to_numpy())
        bounds+=list(np.quantile(d,[.005,.995]))
        left.plot(d,np.arange(1,len(d)+1)/len(d),label=f"seed {seed}",color=color,lw=2.)
        left.plot(np.median(d),.5,"o",color=color)
        t=pd.read_csv(path/"last_open_before_forced_exit.csv")
        for i,side in enumerate(("long","short")):
            values=t[t.side.eq(side)].estimated_high_minus_low.to_numpy()
            x=2*i+.55*idx
            offsets=np.linspace(-.12,.12,len(values))
            right.scatter(x+offsets,values,s=18,color=color,alpha=.5)
            right.plot([x-.15,x+.15],[np.median(values)]*2,color=color,lw=3)
    left.axvline(0,color="#444",lw=.8)
    left.axhline(.5,color="#999",linestyle=":",lw=.8)
    left.set_xlim(min(bounds),max(bounds));left.set_ylim(0,1)
    left.set_title("Все 4 445 разрешённых тактов",loc="left",fontsize=11)
    left.set_xlabel("Сдвиг оценки лучшего входа относительно FLAT")
    left.set_ylabel("Доля состояний с меньшим сдвигом")
    left.legend(frameon=False,fontsize=9)
    right.axhline(0,color="#777",lw=.8)
    right.axhline(-.10,color="#222",linestyle="--",lw=1.,label="Известный эффект двух комиссий")
    right.set_xticks([0,.55,2,2.55],["LONG\n31","LONG\n73","SHORT\n31","SHORT\n73"])
    right.set_title("Последний вход перед закрытием, 16 дней",loc="left",fontsize=11)
    right.set_ylabel("Оценённый сдвиг преимущества")
    right.legend(frameon=False,loc="lower right",fontsize=8)
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#dfe5e6",lw=.5)
    fig.suptitle("Как меняется оценка при росте цены одной стороны с 0,20 до 0,25 USD",fontsize=14)
    fig.savefig(OUT/"cost_semantics.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":run()
