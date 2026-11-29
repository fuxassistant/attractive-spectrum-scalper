"""Plot the frozen actor's June 1 episode against its formation window and previous observed weekday."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def run(root):
    src = root / "events_test_v1/2026"
    bars = pd.read_parquet(src / "bars.parquet").set_index("minute")
    events = pd.read_parquet(src / "events.parquet")
    birth = 29671455
    e = events[events.episode_id.eq(birth)]
    lo, hi = e.iloc[0][["lower", "upper"]]
    past = bars.loc[birth-48:birth-1, "close"]
    assert max(abs(past.quantile([.1,.9]).to_numpy()-[lo,hi])) < 1e-7
    end = int(pd.read_parquet(src/"observation.parquet").set_index("episode_id").loc[birth,"end_minute"])
    fig, (overview, local) = plt.subplots(1,2,figsize=(12,4.4),gridspec_kw={"width_ratios":[1,1.5]},layout="constrained")
    times = pd.to_datetime(bars.index,unit="m",utc=True)
    for label, day in [("Предыдущий день","2026-05-29"),("Текущий день до входа","2026-06-01")]:
        subset=bars[(times.strftime("%Y-%m-%d")==day)&(bars.index<=29671529)]
        overview.plot((subset.index%1440)/60,subset.close,lw=1,label=label)
    overview.legend(fontsize=8);overview.set(xlabel="Час UTC",ylabel="XAUUSD, USD/oz", title="Два торговых дня для сравнения")
    cut=bars.loc[birth-48:end-1]
    local.plot(cut.index+1-birth,cut.close,color="#39434e",lw=1)
    local.axvspan(-48,0,color="gray",alpha=.16,label="48 минут формирования")
    for price in (lo,hi,(lo+hi)/2):
        local.hlines(price,0,end-birth,color="#547aa5",linestyle=":" if price==(lo+hi)/2 else "-")
    for side,color,name in [(1,"#31816a","Кандидат LONG"),(-1,"#b16c48","Кандидат SHORT")]:
        candidates=e[e.side.eq(side)]
        local.scatter(candidates.decision_minute-birth,candidates.signal_close,color=color,s=12,label=name)
    local.scatter([75],[4520.54],marker="v",s=80,color="black",label="Выбранный шорт")
    local.set(xlabel="Минуты от фиксации стенок в 04:15 UTC",title="Коридор 1 июня и выбор игрока")
    local.legend(fontsize=8);fig.savefig(root/"recheck_walls.png",dpi=145);plt.close(fig)


if __name__=="__main__":
    run(Path("research_results/amplitude_player_v1"))
