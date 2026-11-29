"""Distribution of excursion risk and the cash contributions behind the hit rate."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .build import OUT


def run():
    r=pd.read_parquet(OUT/"risk.parquet").query("bank=='clock' and split=='test'")
    c=pd.read_csv(OUT/"contact_components.csv").query("split=='test' and radius==2")
    fig,(left,right)=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    for status,label,color in [("RETURN","Вернулась к POI","#237667"),("NO_RETURN","До события не вернулась","#aa5a47")]:
        v=np.sort(r.loc[r.status.eq(status),"mae"].dropna())
        left.step(v,100*(1-np.arange(len(v))/len(v)),where="pre",label=f"{label} · {len(v)}",color=color,lw=2)
    left.set(xlim=(0,24),ylim=(0,102),xlabel="Просадка от исполнимого входа, USD/oz",ylabel="Доля эпизодов с такой просадкой или глубже, %",
             title="Чего стоило дождаться возврата")
    left.legend(frameon=False)
    caps=[2,4,8,np.inf]
    for status,offset,color,label in [("RETURN",-.18,"#237667","Был возврат"),("NO_RETURN",.18,"#aa5a47","Возврата не было")]:
        g=c[c.eventual==status].set_index("cap").reindex(caps)
        right.bar(np.arange(len(caps))+offset,g.cash,.35,color=color,label=label)
    right.axhline(0,color="#666",lw=.8)
    right.set(xticks=np.arange(len(caps)),xticklabels=["2","4","8","без"],xlabel="Стоп от входа, USD/oz",
              ylabel="Сумма известных выплат, USD на 1 унцию",title="Закрытие по факту касания или по риску")
    right.legend(frameon=False)
    for ax in (left,right):
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.17)
        ax.set_axisbelow(True)
    fig.suptitle("GC · первый уход на 2 USD от POI · 1 июня — 1 сентября 2026",fontsize=14)
    fig.savefig(OUT/"cost_of_return.png",dpi=145,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    run()
