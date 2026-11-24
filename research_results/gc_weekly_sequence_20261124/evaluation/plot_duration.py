"""Chart the separate value of recent brick speed and predicted break in 44 future weeks."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ledger import HERE


def main():
    table = pd.read_csv(HERE / "risk_speed.csv")
    table = table[table.target.eq("seconds")].set_index("risk_source")
    chronological = pd.read_csv(HERE / "risk_speed_weeks.csv")
    weekly = chronological[chronological.target.eq("seconds") &
                           chronological.risk_source.eq("speed_plus_mamba")].sort_values("week")
    assert len(weekly) == 44
    variants = ["mechanic_session", "mechanic_session_plus_mamba", "speed", "speed_plus_mamba"]
    labels = ["Механика и сессия", "+ прогноз слома", "+ темп кирпичей", "Темп и прогноз слома"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.2, 4.5), gridspec_kw={"width_ratios":[1, 1.35]})
    fig.subplots_adjust(left=.16, right=.97, top=.73, bottom=.19, wspace=.36)
    fig.text(.035,.92,"Сколько времени будет занята позиция?",fontsize=19,weight="bold",color="#172633")
    fig.text(.035,.84,"GC · прогноз в момент входа · 20 974 известных закрытия · ноябрь 2025 — сентябрь 2026",
             fontsize=10,color="#445563")
    y = np.arange(4)
    vals = table.loc[variants,"loss"].to_numpy()
    left.barh(y,vals,color=["#9aa7b1","#8991bb","#58a799","#176959"],height=.59)
    left.set_yticks(y,labels)
    left.invert_yaxis()
    left.set_xlim(0,238)
    left.set_xlabel("Средняя ошибка, секунды")
    left.set_title("На одной и той же очереди",loc="left",fontsize=11,pad=12)
    for i,x in enumerate(vals):
        left.text(x+3,i,f"{x:.1f}".replace(".",","),va="center",fontsize=10)
    gain = -weekly.loss_difference.to_numpy()/weekly.known.to_numpy()
    right.bar(np.arange(44),gain,color=np.where(gain>=0,"#25816e","#b44c41"),width=.83)
    right.axhline(0,color="#4a535d",linewidth=.8)
    right.set_title("Что прогноз слома добавил к темпу кирпичей",loc="left",fontsize=11,pad=12)
    right.set_ylabel("Снижение ошибки, секунды")
    right.set_xticks([0,9,21,34,43],["3 ноя","5 янв","30 мар","29 июн","31 авг"])
    right.set_xlabel("Начало проверочной недели")
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(axis="both",length=3,labelsize=9)
    fig.savefig(HERE/"duration_value.png",dpi=155,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
