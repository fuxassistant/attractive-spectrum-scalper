"""Display both-sided mobility and first-side discrimination on common research dates."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .dataset import OUT


def run():
    s=pd.read_csv(OUT/"poi_passage_scores.csv")
    s=s[s.model.eq("poi_flow") & s.split.eq("all")]
    kinds=[("any","prevalence","Достигла любой"),("both","prevalence","Достигла обеих"),
           ("plus_first_given_hit","auc","Первая сторона при достижении, AUC")]
    index=["sec30","sec120","sec600","brick6","brick12","landmark"]
    labels=["30 секунд","2 минуты","10 минут","6 кирпичей","12 кирпичей","След. ориентир"]
    fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
    for row,(stage,title) in enumerate([("initial","4→2"),("touch","Касание")]):
        for k,(target,field,heading) in enumerate(kinds):
            ax=axes[row,k]
            t=s[s.stage.eq(stage)&s.task.eq(target)].pivot(index="horizon",columns="radius",values=field)
            mat=t.reindex(index=index,columns=[1,3,5]).to_numpy()
            image=ax.imshow(mat,vmin=0 if field=="prevalence" else .2,
                vmax=1. if field=="prevalence" else .8,cmap="Blues" if field=="prevalence" else "RdBu",
                interpolation="nearest",aspect="auto")
            if row==0:ax.set_title(heading)
            ax.set_xticks(range(3),["±1","±3","±5"])
            ax.set_yticks(range(6),labels if k==0 else [])
            if k==0:ax.set_ylabel(title)
            for i in range(6):
                for j in range(3):
                    a=mat[i,j]
                    if not np.isfinite(a):v="—"
                    elif field=="prevalence":
                        v=("<1%" if 0<a<.01 else ">99%" if .99<a<1 else f"{100*a:.0f}%")
                    else:v=f"{a:.2f}".replace(".",",")
                    dark=(a>.65 if field=="prevalence" else abs(a-.5)>.18)
                    ax.text(j,i,v,ha="center",va="center",color="white" if dark else "#18202b",fontsize=11)
            ax.set_xlabel("Границы, USD за унцию")
            for spine in ax.spines.values():spine.set_visible(False)
    fig.suptitle("Как размер движения отличается от выбора стороны\nАпрель–сентябрь, признаки и коэффициенты зафиксированы до апреля",fontsize=14)
    fig.savefig(OUT/"poi_passage.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":run()
