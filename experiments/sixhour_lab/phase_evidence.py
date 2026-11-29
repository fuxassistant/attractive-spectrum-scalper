"""Summarize archived experiments on their own calendars and render the cross-venue comparison."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from .phase_range_minutes import SAVE
from .legacy import RESULT


def sw(x):
    if pd.isna(x):
        return "—"
    return f"{x:+,.2f}".replace(","," ").replace(".",",").replace("-","−")


def fmtrow(values):
    return "| "+" | ".join(str(v) for v in values)+" |"


def plot(data):
    phase=RESULT.parents[1]/"sixhour_flow/canonical/quarter_check"
    sampled=pd.read_csv(phase/"frozen_stress.csv")
    sampled=sampled[(sampled.kind=="edge")&(sampled.origin=="sampled")&(sampled.source=="sampled")&
                    (sampled.cutoff=="2026-04-01")&(sampled.coverage=="paired")&(sampled.latency==100)&
                    (sampled.sizing=="one_oz")&(sampled["mode"]=="frozen")]
    periods=["2013_18","2019_21","2022_24","late_2025","spring","summer","september"]
    labels=["2013–18","2019–21","2022–24","01.25–03.26","Апр–май","Июн–1 сен","Сентябрь*"]
    series=[]
    for venue,method,label in (("spot_M1_mid_scenario","range","cTrader M1, касание по диапазону"),
                    ("spot_M1_mid_scenario","close","cTrader M1, закрытие в полосе"),
                    ("GC_seconds_to_M1_mid_scenario","range","GC, агрегирован до M1")):
        g=data[(data.venue==venue)&(data.organizer==method)&(data.kind=="edge")&(data.policy=="fixed")].set_index("era")
        series.append((label,g.cash_median_week.reindex(periods)))
    series.append(("GC, рыночная заявка 100 мс",pd.Series(dict(zip(
        sampled.split.map({"cal":"spring","test":"summer","forward":"september","sep":"september"}),sampled.median_week))).reindex(periods)))
    arr=np.array([s.to_numpy(float) for _,s in series])
    fig,ax=plt.subplots(figsize=(10.7,4.2))
    fig.subplots_adjust(left=.27,right=.98,top=.78,bottom=.25)
    cm=plt.colormaps["RdBu"].copy()
    cm.set_bad("#e5e7e8")
    ax.imshow(np.ma.masked_invalid(arr),cmap=cm,norm=TwoSlopeNorm(vmin=-30,vcenter=0,vmax=30),aspect="auto")
    ax.set_yticks(range(len(series)),[k for k,_ in series],fontsize=9)
    ax.set_xticks(range(len(periods)),labels,fontsize=9)
    for i in range(len(series)):
        for j in range(len(periods)):
            v=arr[i,j]
            if np.isfinite(v):
                ax.text(j,i,sw(v),ha="center",va="center",color="white" if abs(v)>17 else "#202327",fontsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0,pad=6)
    fig.text(.035,.93,"Первое касание экстремума прошлой сессии",fontsize=15,weight="bold")
    fig.text(.035,.855,"Отражение в Лондоне и проход в позднем Нью-Йорке. Медианный результат известной недели, USD/oz.",fontsize=10)
    fig.text(.035,.094,"* M1 до 10 сентября. Нативный GC до 25-го: по трём наблюдаемым блокам +14,40, по двум пятидневным неделям −8,30.",fontsize=8.5)
    fig.text(.035,.040,"Серый — вне покрытия. M1 использует сценарный расход 0,45 за круг. У нативного GC две реальные стороны книги и нулевая комиссия.",fontsize=8.5)
    fig.savefig(SAVE/"phase_eras.png",dpi=155,facecolor="white")
    plt.close(fig)


def make():
    scores=pd.read_csv(SAVE/"scores.csv")
    plot(scores)
    src=RESULT.parents[1]/"sixhour_flow/canonical/quarter_check"
    acct=pd.read_csv(src/"frozen_stress.csv")
    subset=acct[(acct.source=="sampled") & (acct.origin=="sampled") & (acct.kind=="edge") &
                (acct.coverage=="paired") & (acct.cutoff=="2026-04-01") & (acct["mode"]=="frozen") &
                (acct.latency==100)&(acct.sizing=="one_oz")]
    text=["# Перенос первого сессионного касания на другой рынок и на другие годы","",
          "На нативном GC первый подход к границе завершённой сессии дал положительную недельную медиану в апреле–мае и летом 2026 года. Проверка с минутным наблюдением повторила летний эффект на двух инструментах. На предыдущих годах cTrader тот же шаблон систематически терял после расходов. Правило фазы было выбрано по GC перед апрелем 2026 года. Его применение к более старым датам является ретроспективной проверкой переносимости. [Нативный эксперимент](../../../sixhour_flow/canonical/quarter_check/REPORT_RU.md) · [График периодов](phase_eras.png)","",
          "## Сессии и определение сделки","",
          "Наблюдаем экстремумы с начала UTC-дня до 08:00 Лондона, затем с 08:00 Лондона до 08:20 Нью-Йорка, затем до 16:00 Лондона. Каждая завершённая фаза публикует минимум и максимум. В следующей фазе регистрируется действительное попадание в полосу ±0,75 USD. Лондон торгует против направления подхода, перекрытие пропускает, поздний Нью-Йорк торгует по направлению подхода. Обе границы выплаты удалены от замороженного экстремума на четверть размаха предшествующей фазы. Максимум один допуск в фазе. При непосещении барьеров выход в конце фазы, по местным зимним и летним часам. Для нового входа крайний час 15:30 Нью-Йорка.","",
          "| Нативный GC | Даты | Сделки | Сумма | Медиана недели | Медиана пятидневных недель |",
          "|---|---:|---:|---:|---:|---:|"]
    periods={"cal":"Апрель–май","test":"Лето","forward":"Сентябрь","sep":"Сентябрь"}
    for r in subset.itertuples():
        text.append(fmtrow([periods.get(r.split,r.split),r.dates,r.orders,sw(r.net),sw(r.median_week),sw(r.five_median)]))
    text+=["","Летом позиции открывались в 61 из 66 дней. Два входа состоялись в 33 днях. Средние выигрыш и проигрыш равны +10,87 и −10,57. До тейка дожили 45 входов, до стопа 36, остальные 13 закрылись в конце фазы. Удержание в медиане 27,7 минуты, в 90-м процентиле около трёх часов. Худшая плавающая выплата −26,60. Летний результат после удаления лучшего дня +128,10. При перестановке реальных направлений внутри недели и фазы с повторным выбором самой карты 94 из 1 024 вариантов достигли той же медианы. Это учитывает выбор фазовой стороны, а более широкий поиск различных геометрий требует следующего независимого периода. [Риск и длительность](../../../sixhour_flow/canonical/quarter_check/frozen_risk.csv) · [Контроль выбора карты](../../../sixhour_flow/canonical/quarter_check/refit_null.csv)","",
          "## Что сохраняется в минутных данных","",
          "У первого минутного варианта сигнал появляется после закрытия бара, диапазон которого пересёк полосу. Точный порядок цен внутри минуты неизвестен. Второй вариант ждёт первого закрытия внутри полосы. В обоих вход посылается к следующему открытию, а выход после наблюдаемого касания барьера совершается на следующем открытии. Используется сценарный расход 0,225 на сторону. Две дополнительные колонки CSV дают исполнение по ценам самих барьеров, если предположить непрерывный путь; величина проскальзывания рыночного выхода может вынести деньги за эти отметки. Неоднозначная первая граница и пропавшие свечи получают отдельные статусы. [Все результаты M1](scores.csv)","",
          "| XAUUSD M1, подтверждённый диапазоном бар | Дни с известной выплатой | Входы | Сумма известных дней | Медиана известной недели | Границы календарной медианы |",
          "|---|---:|---:|---:|---:|---:|"]
    for r in scores[(scores.venue=="spot_M1_mid_scenario")&(scores.kind=="edge")&(scores.policy=="fixed")&(scores.organizer=="range")].itertuples():
        if r.era not in ("2019_21","2022_24","late_2025","spring","summer"):
            continue
        period={"2019_21":"2019–2021","2022_24":"2022–2024","late_2025":"Январь 2025 – март 2026","spring":"Апрель–май 2026","summer":"Июнь – 1 сентября 2026"}[r.era]
        text.append(fmtrow([period,f"{r.known_dates}/{r.dates}",r.orders,sw(r.known_net),sw(r.cash_median_week),sw(r.calendar_low)+" … "+sw(r.calendar_high)]))
    spot=pd.read_csv(SAVE/"native_spot_scores.csv")
    spot=spot[(spot.source=="second_grid") & (spot.kind=="edge") & (spot.policy=="fixed") &
              (spot.latency_ms==100)&(spot.spot_rt==.25)].set_index("coverage")
    z=spot.loc["full_record"]
    y=spot.loc["skip_after_feed_loss"]
    text+=["",f"На четырёх неделях реальной глубины cTrader появилось {int(z.orders)} приказа по Лондону и Нью-Йорку. При 100 мс на заявку и дополнительной комиссии 0,25 за круг непрерывная запись обоих окон дала {int(z.known)} из 20 полных дневных исходов, сумма {sw(z.net)}, полностью известных недель {int(z.known_weeks)}. Если в реальном времени отказываться от новых входов в фазе сразу после потери потока, известны {int(y.known)} дней, сумма {sw(y.net)} и {int(y.known_weeks)} полные недели. У уже открытой позиции цена выхода всё равно должна быть известна. [Дневная книга cTrader](native_spot_days.csv) · [Правила учёта пропусков](native_spot_scores.csv)","",
          "## Совместная торговля с GRU на одном контракте","",
          "У каждого игрока продолжается собственный теневой счёт. В общей позиции первый поступивший приказ занимает один контракт до действительного выхода. Сигналы второго игрока в это время помечаются пропущенными. Обратная ставка сравнивается на тех же часах предложения. У альтернативного распределения ролей GRU принимает новые входы только в фактическое перекрытие фаз из этого эксперимента. Сумма относится к независимым дневным стартам с капиталом 10 000. В таблице одни и те же даты и недели внутри группы игрока. [Исполненные входы](hybrid_selected.parquet) · [Все даты и варианты](hybrid_scores.csv)","",
          "| Игроки, лето 2026 | Сумма | Медиана общей недели | Дни с ≥2 входами | После трёх лучших дней |",
          "|---|---:|---:|---:|---:|"]
    hybrid=pd.read_csv(SAVE/"hybrid_scores.csv")
    labels={"gru_only_normal":"Одна GRU","phase_only_normal":"Только сессионный уровень",
            "first_free_normal":"Первая свободная позиция","assigned_phase_normal":"Разные фазы"}
    for r in hybrid[(hybrid.parent=="seed31_oneway0.225")&(hybrid.period=="summer")&(hybrid.calendar=="session_weekdays")].itertuples():
        if r.policy in labels:
            text.append(fmtrow([labels[r.policy],sw(r.net),sw(r.median_week),f"{int(r.at_least_two)}/{r.common_days}",sw(r.without_best3)]))
    text+=["","У календаря сессионной карты и у общего календаря двух игроков разные требования к покрытию. Это объясняет различие чисел для одной стратегии в первой и последней таблицах. Механизм отбора первой свободной позиции повышает частоту дней с несколькими сделками. Его денежную ценность существенно меняют веса GRU и несколько крупных сделок.","",
           "Самостоятельное обновление по последним 20 завершённым контактам в каждой фазе часто заменяет отрицательную медиану нулём за счёт пропуска входов. Последние 252 завершённых сигнала фазы могут охватывать больше календарного года. Проверены фиксированная карта, обучение по предыдущим состояниям, ближайшие по масштабу случаи и перенос на одинаково устроенные внутренние четверти диапазона. [Адаптивные счета](adaptive_scores.csv) · [Выплаты по известному перед началом фазы размаху](cohorts.csv)"]
    (SAVE/"REPORT_RU.md").write_text("\n".join(text)+"\n",encoding="utf8")


if __name__=="__main__":
    make()
