"""Plot the test account at the close of each observed primary date, with a paired stop-only panel."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .account import cohort_dates


def run(root):
    book=pd.read_parquet(root/"test_run_v1"/"score"/"ledger.parquet")
    book=book[book.date.isin(cohort_dates()["primary"])]
    daily=book.pivot_table(index="date",columns="role",values="net",aggfunc="sum").sort_index()
    running=daily.cumsum()
    with plt.rc_context({"font.size":10,"axes.spines.right":False,"axes.spines.top":False}):
        fig,(ax,pair)=plt.subplots(2,1,sharex=True,figsize=(10.0,6.0),gridspec_kw={"height_ratios":[2.6,1]})
        fig.subplots_adjust(left=.11,right=.96,bottom=.16,top=.83,hspace=.28)
        fig.suptitle("XAUUSD · один счёт на 52 новых для игрока датах",x=.05,y=.97,ha="left",fontsize=17,weight="bold")
        fig.text(.05,.89,"Июнь, июль и 1–9 сентября 2026 года  ·  0,50 USD/oz за полный круг",fontsize=11)
        x=np.arange(len(daily))
        colors=["#666666","#9a6146","#466a9c","#007666"]
        roles=["wait","mechanical_hard","active_same_entry_hard","active_player"]
        labels=["WAIT","Первый контакт, обычный стоп","Выбранный вход, обычный стоп","Активный игрок с управлением"]
        for role,color,label in zip(roles,colors,labels):
            ax.plot(x,running[role],label=label,color=color,linewidth=1.8,linestyle="--" if role=="active_same_entry_hard" else "-")
        ax.set_ylabel("Накопленная известная\nсумма, USD/oz")
        ax.legend(loc="best",frameon=False,fontsize=9)
        pivot=book[book.role.isin(["active_player","active_same_entry_hard"])].pivot(index=["episode_id","date"],columns="role",values="net")
        delta=(pivot.active_player-pivot.active_same_entry_hard).groupby("date").sum().reindex(daily.index)
        pair.axhline(0,color="#9a9a9a",linewidth=.7)
        pair.step(x,delta.cumsum(),where="post",color="#007666",linewidth=1.9)
        pair.set_ylabel("Вклад изменения\nстопа, USD/oz")
        dates=pd.to_datetime(daily.index)
        ticks=list(dict.fromkeys([0,*np.flatnonzero(dates.month[1:]!=dates.month[:-1])+1,len(dates)-1]))
        pair.set_xticks(ticks,[dates[i].strftime("%d.%m") for i in ticks])
        pair.set_xlabel("Запланированные даты испытания, UTC")
        for a in (ax,pair):
            a.grid(axis="y",alpha=.22)
        fig.text(.05,.035,"Сверху — известные итоги счетов. Снизу — накопленная парная разность на одних и тех же выбранных входах.",fontsize=9)
        fig.savefig(root/"accounts_primary.png",dpi=145)
        plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    run(p.parse_args().root)
