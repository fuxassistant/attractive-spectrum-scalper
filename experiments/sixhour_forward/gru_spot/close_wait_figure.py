"""Show matched cash differences for the 16 predeclared spot dates."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from .close_wait_market import OUT
from .market import DEST


def run():
    a=pd.read_csv(OUT/"cash_attribution_daily.csv").query("anchor=='daily_10000' and rule=='fixed_0225'")
    ref=pd.read_csv(DEST/"fixed_daily.csv").query("model=='enriched_adaptive'")
    a=a[a.day.isin(ref.loc[ref.spot_rt_0.notna(),"day"])]
    names={"correctday":"Исправленный день","paperstate":"Текущие гипотезы","paperhistory":"История гипотез",
           "paperratio":"Цена / ATR","delayedfeed":"Задержанные внешние M3","cautious":"Асимметричная ошибка Q"}
    def label(tag):
        prefix,params=tag.split("seed")
        seed,cost=params.split("_oneway")
        return f"{names.get(prefix.rstrip('_'),'Исходные')} · {seed} · {cost.replace('.',',')}"
    fixed=["fixed_350","fixed_750","fixed_1000","fixed_3000"]
    p=a[a.wait_rule.isin(["fixed_0",*fixed])].pivot(index=["model","day"],columns="wait_rule",values="net").dropna()
    support=p.groupby(level="model").size()
    v=p[fixed].sub(p.fixed_0,axis=0).groupby(level="model").sum()
    v=v.loc[sorted(v.index,key=lambda name:(not name.startswith("seed"),label(name).split(" · ")[0],
        int(name.split("seed")[1].split("_")[0]),float(name.split("oneway")[1])))]
    max_abs=max(1.,float(np.abs(v.to_numpy()).max()))
    fig,ax=plt.subplots(figsize=(8.8,.38*len(v)+1.8),layout="constrained")
    im=ax.imshow(v.to_numpy(),cmap="RdBu",norm=TwoSlopeNorm(vmin=-max_abs,vcenter=0,vmax=max_abs),aspect="auto")
    ax.set_xticks(range(4),["350 мс","750 мс","1 сек","3 сек"])
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(v)),[label(s)+(f" · {support[s]} д." if support[s]!=16 else "") for s in v.index],fontsize=9)
    ax.tick_params(axis="both",length=0)
    ax.set_title("Изменение выплаты при ожидании перед отправкой",fontsize=14,loc="left",pad=31)
    ax.set_xlabel("USD · RT 0,25 · порог смены 0,225 · $10 000 ежедневно · 16 дат, кроме двух пометок",fontsize=8,labelpad=7)
    for iy in range(len(v)):
        for ix in range(4):
            val=float(v.iat[iy,ix])
            ax.text(ix,iy,f"{val:+.2f}".replace(".",","),ha="center",va="center",
                color="white" if abs(val)>max_abs*.53 else "#152c36",fontsize=9)
    for spine in ax.spines.values():spine.set_visible(False)
    fig.savefig(OUT/"cash_change.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":run()
