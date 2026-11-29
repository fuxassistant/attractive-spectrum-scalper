"""Weekly cash and execution-delay sensitivity for the rare-entry rule."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.dates import MonthLocator,DateFormatter

HERE=Path(__file__).resolve().parent
dates=pd.date_range("2025-11-03",periods=44,freq="W-MON")
weekly=pd.read_csv(HERE/"session_weekly.csv").set_index("fold_id").reindex(range(44))
delay=pd.read_csv(HERE/"session_latency.csv")
fig,(ax,bx)=plt.subplots(2,1,figsize=(8.4,6.4),height_ratios=[2,1],layout="constrained")
rules=[("original","Постоянный порог 0,55","#777f82","--"),
       ("context_threshold_global","Общий порог с похожей активностью","#c26c22",":"),
       ("context_threshold","Порог по часам, механике и VWAP","#175e67","-")]
for name,label,color,ls in rules:
    ax.plot(dates,weekly[name].cumsum(),color=color,ls=ls,lw=1.8,label=label)
    g=delay[delay.rule.eq(name)]
    bx.plot(g.ms,g.net,color=color,ls=ls,lw=1.8,marker="o")
ax.set(title="Баланс на известных закрытиях по проверочным неделям",ylabel="Сумма, USD/oz")
ax.legend(frameon=False,loc="upper left",fontsize=9)
ax.xaxis.set_major_locator(MonthLocator(interval=2));ax.xaxis.set_major_formatter(DateFormatter("%m.%y"))
bx.set(title="Те же опубликованные заявки при другой задержке обеих сторон",ylabel="Сумма, USD/oz",
       xlabel="Задержка каждого исполнения, мс",xticks=[50,100,200,500])
for plot in [ax,bx]:
    plot.spines[["top","right"]].set_visible(False)
    plot.grid(axis="y",alpha=.22)
    plot.axhline(0,color="#5d6b72",lw=.8)
fig.savefig(HERE/"session_cash.png",dpi=145)
plt.close(fig)
