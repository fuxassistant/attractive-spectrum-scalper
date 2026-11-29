"""Display the full calendar and the separately learnable magnitude of short risk."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .features import OUT


def run():
    fig=plt.figure(figsize=(12,8.5),layout="constrained")
    gs=fig.add_gridspec(2,2,height_ratios=[1.45,1]);a=fig.add_subplot(gs[0,:]);b=fig.add_subplot(gs[1,0]);c=fig.add_subplot(gs[1,1])
    w=pd.read_csv(OUT/"calendar_weeks.csv")
    w=w[(w.arm=="fixed")&(w.support=="strategy_execution")&(w.split!="cal")]
    frame=w[w.model.isin(["full_day","stop_flow_80_bounded_initial_risk"])].copy()
    frame["key"]=frame.week+frame.split.map({"test":"a","sep":"b"})
    keys=sorted(set(frame.key)|{"2026-09-14b"});x0=np.arange(len(keys))
    for m,name,offset,color in (("full_day","Вход полной унцией, фиксированная защита",-.18,"#3b6782"),
                             ("stop_flow_80_bounded_initial_risk","Общий календарь риска, адаптивный стоп и объём",.18,"#ad7952")):
        x=frame[frame.model==m].set_index("key").reindex(keys);known=x.net.notna()
        a.bar(x0[known]+offset,x.loc[known,"net"],width=.35,color=color,label=name)
        # Distinguish incomplete price evidence from absent source week.
        und=x.net.isna()&x.dates.notna()
        a.scatter(x0[und]+offset,np.zeros(und.sum()),marker="x",s=38,color=color)
    miss=keys.index("2026-09-14b");a.axvspan(miss-.45,miss+.45,color="#adb0b1",alpha=.3)
    a.axhline(0,color="#444",lw=.8);a.set_ylabel("USD на унцию")
    labels=[q[8:10]+"."+q[5:7]+("†" if q[:10]=="2026-08-31" and q[-1]=="b" else "") for q in keys]
    a.set_xticks(x0,labels,rotation=50,ha="right",fontsize=9);a.legend(ncol=1,fontsize=9,loc="upper right")
    a.set_title("01 июня – 25 сентября 2026 · результат по наблюдавшимся неделям",loc="left")
    a.set_xlabel("× — неизвестное исполнение. Серым отмечена неделя без ленты. † — часть недели после границы выборок.")
    rr=pd.read_csv(OUT/"risk_regimes.csv");rr=rr[(rr.side=="with")&(rr.target=="30s_mae")]
    xx=np.arange(2)
    for tag,name,dx,col in (("low25","Нижняя четверть прогноза",-.18,"#7ba6ac"),("high25","Верхняя четверть",.18,"#367478")):
        val=rr[rr.bin==tag].set_index("split").loc[["test","sep"],"actual_q80"].to_numpy()
        b.bar(xx+dx,val,.35,color=col,label=name)
        for x,y in zip(xx+dx,val):b.text(x,y+.035,f"{y:.2f}",ha="center",fontsize=9)
    b.set_ylim(0,3.75);b.set_xticks(xx,["Июнь – 1 сент.","2–25 сент."]);b.set_ylabel("USD на унцию");b.legend(loc="upper left",fontsize=8)
    b.set_title("Наблюдавшийся 80-й процентиль\nпросадки позиции за 30 секунд",loc="left",fontsize=11)
    controls=pd.read_csv(OUT/"risk_width_controls.csv")
    for j,split in enumerate(("test","sep")):
        s=controls[controls.split==split];v=s[s.model.str.startswith("historical_draw")].med
        pos=s[s.model=="flow_width_flow_size"].med.iloc[0]
        c.boxplot(v,positions=[j],widths=.48,showfliers=False,patch_artist=True,
                  boxprops=dict(facecolor="#c6d6dd"),medianprops=dict(color="#304c5c"))
        c.scatter(j+.13,pos,marker="D",color="#a05e3d",s=35,zorder=4,label="Фактическое правило" if j==0 else None)
    c.axhline(0,color="#444",lw=.7);c.set_xticks(xx,["Июнь – 1 сент.","2–25 сент."]);c.set_ylabel("Медиана недели, USD/oz")
    c.set_title("Ширина стопа по признакам и 64 контроля\nс выбором ширины из прошлых наблюдений",loc="left",fontsize=11)
    c.legend(loc="lower left",fontsize=8)
    for ax in (a,b,c):ax.grid(axis="y",alpha=.16)
    fig.savefig(OUT/"weekly_risk_and_activity.png",dpi=140);plt.close(fig)


if __name__=="__main__":run()
