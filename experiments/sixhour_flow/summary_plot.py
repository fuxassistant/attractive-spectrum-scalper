"""Weekly risk and matched outcome panels for the fixed causal research protocol."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .features import OUT


def run():
    a=pd.read_csv(OUT/"event_weeks.csv")
    a=a[(a.model=="full")&(a.fit=="day")&(a.arm=="fixed")&(a.lat==100)&(a.control=="forecast")]
    a=a.assign(period=a.split.map({"cal":0,"test":1,"sep":2})).sort_values(["period","week"])
    a["tag"]=a.week.str.slice(5)+(a.split.eq("sep")&a.week.eq("2026-08-31")).map({True:"*",False:""})
    f=pd.read_csv(OUT/"paired_prediction.csv")
    f=f[(f.panel=="grid60")&(f.base=="geometry")&(f.rich=="both")&(f.split=="test")]
    f=f.set_index("target")
    fig,ax=plt.subplots(2,1,figsize=(12,8),height_ratios=[1.8,1],layout="constrained")
    c=np.where(a.net>0,"#267963","#bf5d4c")
    x=np.arange(len(a))
    ax[0].bar(x,a.net.fillna(0),color=c,width=.7)
    for pos,r in enumerate(a.itertuples()):
        if r.unknown:ax[0].scatter(pos,0,marker="x",s=48,color="#2e2e2e")
    ax[0].axhline(0,color="#555",lw=.8)
    for split in ("test","sep"):
        ids=np.flatnonzero(a.split==split)
        ax[0].axvline(ids.min()-.5,color="#6e7775",linestyle=":",linewidth=1)
    ax[0].set_xticks(x,a.tag,rotation=60,ha="right",fontsize=8)
    ax[0].set_ylabel("USD на унцию")
    ax[0].set_title("Чистый результат за наблюдаемую часть календарной недели",loc="left")
    ax[0].text(.012,.95,"× означает неизвестное исполнение внутри недели. * отмечает отдельный сентябрьский блок.",
               transform=ax[0].transAxes,va="top",fontsize=9,bbox=dict(facecolor="white",edgecolor="none",alpha=.9))
    tags=["reached","first","room","loss"];labels=["Дойти до POI","Дойти раньше стопа","Благоприятный ход","Неблагоприятный ход"]
    sel=f.loc[tags]
    y=np.arange(4)
    v=sel.mean_week_gain.to_numpy()
    ax[1].errorbar(v,y,xerr=[v-sel.lo.to_numpy(),sel.hi.to_numpy()-v],fmt="o",color="#256c73",capsize=4)
    ax[1].axvline(0,color="#555",lw=.8)
    ax[1].set_yticks(y,labels);ax[1].invert_yaxis()
    ax[1].set_xlabel("Среднее снижение потери по 14 неделям, недельный bootstrap 95%\nДля касаний использован Brier, для амплитуды MAE log(1 + USD/oz)")
    ax[1].set_title("Что добавили принты, колебания котировок и кирпичи к геометрии часового маршрута",loc="left")
    for axis in ax: axis.grid(axis="y",alpha=.14)
    fig.savefig(OUT/"weekly_and_targets.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    run()
