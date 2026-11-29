"""Late-period activity and matched net effect of granting a second attempt."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .series import OUT


def main():
    a=pd.read_csv(OUT/"series_activity.csv").query("split=='test'").set_index("state")
    p=pd.read_csv(OUT/"paired_accounts.csv").query(
        "split=='test' and latency_ms==100 and cohort=='all' and control=='one_shot'").set_index("rule")
    d=pd.read_csv(OUT/"depth_paired.csv").query(
        "latency_ms==100 and scope=='all' and control=='one_shot'").set_index("rule")
    for rule,v in d.iterrows():
        p.loc[rule,["per_onset","common_days","lo","hi"]]=[v["mean"],v.days,v.lo,v.hi]
    fig,(ax,bx)=plt.subplots(2,1,figsize=(8.9,8.6),gridspec_kw={"height_ratios":[.82,1.18]},layout="constrained")
    groups=[("departed_no_retest","Ушла без возврата"),("retested_no_confirmation","Вернулась, нет подтверждения"),
            ("reclaim","Вернулась и удержалась внутри"),("accept_outside","Вернулась и удержалась снаружи")]
    bars=ax.barh(range(4),[a.at[k,"n"] for k,_ in groups],color=["#91a6b3","#91a6b3","#338576","#4775a5"])
    ax.set_yticks(range(4),[name for _,name in groups]);ax.invert_yaxis();ax.bar_label(bars,padding=4)
    ax.set_xlabel("Число исходных стопов");ax.set_xlim(0,255)
    ax.set_title("Что произошло у стенки\n522 стопа, до 120 секунд на повторный тест",loc="left",fontsize=12)
    rules=[("immediate_same_1","Сразу повторить"),("immediate_flip_1","Сразу развернуться"),
           ("immediate_same_2","Повторить с удвоением"),("semantic_1","Выбрать по трём секундам"),
           ("semantic_2","Выбрать сторону и удвоить"),("reclaim_only_1","Только возврат внутрь"),
           ("add_confirmed_1","Долить в открытую позицию"),("learned_1","Разрешить модели выбрать")]
    for i,(k,name) in enumerate(rules):
        v=p.loc[k]
        bx.plot([v.lo,v.hi],[i,i],lw=3,color="#54778c",solid_capstyle="round")
        bx.scatter(v.per_onset,i,color="#863d43",s=44,zorder=3)
    bx.set_yticks(range(len(rules)),[f"{lab}  ({int(p.at[k,'common_days'])} дн.)" for k,lab in rules])
    bx.set_ylim(len(rules)-.5,-.5);bx.axvline(0,ls="--",color="#777")
    bx.set_xlabel("Прибавка к одной попытке, USD/oz на сигнал")
    bx.set_title("Что добавила тактика к результату\n5 минут, парный 95% интервал по дням",loc="left",fontsize=12)
    for axis in (ax,bx):
        axis.spines[["top","right"]].set_visible(False)
        axis.grid(axis="x",alpha=.18);axis.set_axisbelow(True)
    fig.suptitle("GC  ·  1 июня — 1 сентября 2026  ·  историческое исполнение",fontsize=15)
    fig.savefig(OUT/"activity_and_risk.png",dpi=145,facecolor="white")
    plt.close(fig)
    paths=pd.read_parquet(OUT/"depth_series_paths.parquet")
    styles={"once":("Одна попытка","#576670"),"retest_semantic":("Повтор одним лотом","#337d83"),
            "retest_semantic_double":("Повтор с лестницей до 4 лотов","#a63746")}
    matrix=paths[paths.arm.isin(styles)].pivot(index=["date","visit_ns"],columns="arm",values="cash")
    missing=matrix.isna().any(axis=1).groupby(level="date").any()
    matrix=matrix[~matrix.index.get_level_values("date").isin(missing[missing].index)]
    days=matrix.index.get_level_values("date").nunique()
    fig,ax=plt.subplots(figsize=(9.5,5.5),layout="constrained")
    for arm,(name,color) in styles.items():
        cash=np.r_[0.,matrix[arm].cumsum().to_numpy()]
        ax.plot(cash,label=f"{name}  ({cash[-1]:.1f})",color=color,lw=2)
    ax.set(xlabel="Порядковый номер исходной возможности на общих датах",
           ylabel="Накопленный результат, USD/oz")
    ax.axhline(0,color="#999",lw=.8);ax.grid(axis="y",alpha=.20)
    ax.legend(loc="lower left",frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Цена повторных попыток у одной стенки GC",fontsize=17)
    ax.set_title(f"Число исходных возможностей: {len(matrix)}   ·   полных дат: {days}   ·   бюджет 7R на серию",fontsize=11)
    fig.savefig(OUT/"ladder_equity.png",dpi=145,facecolor="white");plt.close(fig)


if __name__=="__main__":
    main()
