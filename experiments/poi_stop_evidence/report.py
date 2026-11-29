"""Render the reproducible post-stop results as one offline, Russian-language report."""
from html import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .accounts import OUT
from experiments.poi_atlas.later import OUT as CALENDAR


NAMES = {
    "wait": "Завершить игру после стопа",
    "archive": "Архивный игрок",
    "combined": "Все поля, майский порог",
    "combined_zero": "Все поля, прогноз выше 0R",
    "combined_probe": "Все поля, порог верхней пятой части мая",
    "snapshot": "Пять текущих величин, майский порог",
    "snapshot_probe": "Пять величин, порог верхней пятой части мая",
}


def table(headers, rows):
    head = "".join(f"<th>{escape(str(name))}</th>" for name in headers)
    body = "".join("<tr>"+"".join(f"<td>{escape(str(x))}</td>" for x in row)+"</tr>" for row in rows)
    return f'<div class="table"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def decimal(value, digits=2, signed=False):
    return format(value, f"{'+' if signed else ''}.{digits}f").replace(".", ",").replace("-", "−")


def latency_plot(pairs):
    labels = ["Архивный игрок", "Все поля, прогноз > 0R", "Пять текущих величин", "Пять величин, мягкий порог"]
    policies = ["archive", "combined_zero", "snapshot", "snapshot_probe"]
    fig, ax = plt.subplots(figsize=(9.0, 3.8), layout="constrained")
    for ms, dy, color in ((100, -.10, "#075e55"), (250, .10, "#a25123")):
        d = pairs.query("continuation_ms==@ms").set_index("policy").loc[policies]
        err = np.stack([d.mean_day-d.lo_day, d.hi_day-d.mean_day])
        ax.errorbar(d.mean_day, np.arange(len(d))+dy, xerr=err, fmt="o", capsize=3,
                    color=color, label=f"{ms} мс")
    ax.axvline(0, color="#323e42", lw=1)
    ax.set_yticks(np.arange(4), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Прибавка к завершению игры после стопа, USD/oz за полный день")
    ax.set_title("Что меняется при задержке дополнительной заявки")
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="best", frameon=False)
    fig.savefig(OUT/"latency.png", dpi=145)
    plt.close(fig)


def september():
    summary = pd.read_csv(OUT/"transfer_snapshot_summary.csv").query("period=='all'").set_index("variant")
    stops = pd.read_parquet(OUT/"transfer_snapshot_stops.parquet")
    anchors = pd.read_parquet(CALENDAR/"later_campaigns.parquet", columns=["day","ts","initial","oneshot"])
    daily = []
    for variant, outcomes in stops.groupby("variant"):
        observed = anchors.merge(outcomes[["anchor_ns","delta"]], left_on="ts", right_on="anchor_ns",
                                 how="left", validate="one_to_one")
        assert observed.anchor_ns.notna().equals(observed.initial.eq("stop"))
        observed.loc[observed.initial.ne("stop"),"delta"] = 0.
        observed["total"] = observed.oneshot + observed.delta
        for day, g in observed.groupby("day"):
            known = g.total.notna() & g.oneshot.notna()
            daily.append(dict(variant=variant, day=day, anchors=len(g), known=known.sum(),
                              complete=known.all(), delta_known=g.loc[known,"delta"].sum(),
                              base_known=g.loc[known,"oneshot"].sum(), total_known=g.loc[known,"total"].sum()))
    days = pd.DataFrame(daily)
    days.to_csv(OUT/"transfer_complete_days.csv", index=False)
    primary, other = summary.loc["zone"], summary.loc["paid"]
    supported = days.query("variant=='zone' and complete")
    text = f"""<h2>Перенос правила на сентябрь</h2>
<p>На оригинальных 13 нативных записях с 2 по 25 сентября развернули прежний отдельный отбор по четвертям часа. Он создал {int(primary.anchors)} плановых моментов и {int(primary.stops)} первых стопов. На этих датах уже проверялись другие правила. Веса модели из пяти полей и майский порог сохранили. Основной отсчёт ведётся от замороженной стенки диапазона. Между возможностями 15 минут, а срок игры 5 минут.</p>
<p>Модель получила {int(primary.public)} сигналов и предложила {int(primary.proposed)} повторных действий ({int(primary.repeats)} в прежнюю сторону, {int(primary.flips)} в противоположную). Неизвестных исполнений среди предложенных действий — {int(primary.unknown_selected)}. На {int(primary.common_anchors)} плановых моментах с известным денежным итогом прибавка к одной попытке составила {decimal(primary.delta,2,True)} USD/oz. Весь счёт на этой выборке {decimal(primary.total,2)} против {decimal(primary.oneshot,2)}. Полностью наблюдаемы {len(supported)} из 13 дат, прибавка на них {decimal(supported.delta_known.sum(),2,True)}. При отсчёте от фактической первой цены входа получилось {int(other.proposed)} предложений и {decimal(other.delta,2,True)} USD/oz на {int(other.common_anchors)} моментах с известным исходом.</p>
<p>Первая сделка этого отбора открывается по рынку после касания заранее замороженной границы. Июньско-августовский POI-игрок открывал первую сделку лимитной заявкой с проверкой очереди. Это проверка переноса между способами отбора. <a href="transfer_snapshot_summary.csv">Даты и обе точки отсчёта</a> · <a href="transfer_complete_days.csv">Полностью наблюдаемые дни</a> · <a href="transfer_snapshot_receipt.json">Архивы и хеш модели</a>.</p>"""
    return text


def main():
    cross = pd.read_csv(OUT/"latency_pairs.csv").query("support=='both_latencies'")
    late = cross[cross.period.eq("late")]
    latency_plot(late)
    rows = []
    for name, title in NAMES.items():
        d = late[late.policy.eq(name)].set_index("continuation_ms")
        hundred, slow = d.loc[100], d.loc[250]
        rows.append([title, int(hundred.days), int(hundred.units), decimal(hundred.delta,1,True),
                     decimal(slow.delta,1,True), decimal(hundred.net,1)])
    results = table(["Правило", "Общие дни", "Сделки при 100 мс", "Добавка при 100 мс",
                     "Добавка при 250 мс", "Весь счёт при 100 мс"], rows)
    html = """<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GC · Решение у стенки после стопа</title><style>
*{box-sizing:border-box}body{margin:0;background:#f7f7f2;color:#173435;font:17px/1.55 'Segoe UI',sans-serif}
main{max-width:1000px;margin:0 auto;padding:24px clamp(15px,4vw,44px) 58px}h1,h2{font-family:Georgia,serif;font-weight:normal;line-height:1.13}
h1{font-size:clamp(2.3rem,5vw,3.8rem);margin:16px 0}h2{font-size:1.8rem;margin:32px 0 10px}p{max-width:83ch}
nav{display:flex;gap:14px;flex-wrap:wrap}a{color:#046764;text-underline-offset:.15em}figure{margin:14px 0}img{width:100%;height:auto;display:block}
figcaption,small{font-size:.89rem;color:#435e61}.table{overflow-x:auto}table{border-collapse:collapse;background:white;width:100%;font-size:.92rem}
td,th{padding:7px 10px;text-align:right;border-bottom:1px solid #cad5cc}td:first-child,th:first-child{text-align:left}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.grid a{font-weight:600}@media(max-width:650px){.grid{grid-template-columns:1fr}body{font-size:16px}td,th{padding:5px}}
</style></head><body><main><nav><a href="#market">Цена и стенка</a><a href="#account">Счёт</a><a href="review/index.html">Шесть слепых разборов</a></nav>
<h1>Что видно после исполнения стопа</h1>
<p>Повторить исходную сделку одним контрактом, развернуться или завершить игру? На GC проверены 685 сигналов за 65 торговых дат с 1 июня по 1 сентября 2026 включительно. Апрель и май использованы для обучения и калибровки. Поздние даты уже изучались в предыдущих экспериментах.</p>
<h2 id="market">Один сигнал объединяет разные движения</h2>
<p>После исполнения стопа прежнее правило проверяет среднюю цену bid/ask каждую секунду. Три подряд отсчёта за одной из границ дают первый публичный сигнал. Отступ от исходной стенки равен 15% ширины коридора, минимум 0,10 USD/oz. Проверка делается до 60 секунд после стопа в пределах исходной пятиминутной игры.</p>
<p>В новых 14 полях — движение цены от исполнения стопа, пройденный путь, возврат от худшей цены, доля времени внутри стенки, число реальных изменений цен и возраст последнего наблюдения. В июльско-августовском окне 368 из 416 сигналов появились менее чем через 6 с. Среди 314 эпизодов с двумя ненулевыми движениями знак прежнего шестисекундного движения разошёлся со знаком движения после стопа 116 раз. Медианное чистое движение исполнимой цены от стопа составило 0R при медианном пройденном пути 2,57R. Длительность наблюдения и спред дублируют два старых поля, а возврат алгебраически связан со смещением и неблагоприятным ходом. <a href="feature_definitions.csv">Определения и распределения</a> · <a href="feature_clock_comparison.csv">Сравнение часов</a>.</p>
<p>Для оценки возврата замораживаем две симметричные границы вокруг mid в момент решения. Дистанция равна большему из 0,5R и расстояния до стенки плюс один тик. Наблюдаем первое достижение границы всем спредом, ограничивая ожидание 30 или 90 секундами. Технический горизонт отсчитывается отдельно от срока торговой заявки.</p>
<figure><a href="technical_summary.png"><img src="technical_summary.png" alt="Исходы движения и разложение ошибки технического прогноза"></a><figcaption>На 623 сигналах снаружи стенки за 90 секунд 284 раза цена вернулась через стенку, 281 раз продолжила движение наружу, 58 раз истекло время. На 62 сигналах внутри получились 28, 31 и 3.</figcaption></figure>
<p>Простая модель учитывает положение у стенки, спред, риск, время, тип сигнала и сторону. Относительно постоянной частоты её log loss для достижения любой из границ улучшилась на 0,0308. Для выбора стороны при достигнутой границе изменение составило +0,0020. При добавлении пути после стопа общая ошибка за 90 с изменилась на +0,0017 с дневным интервалом от −0,0094 до +0,0127. <a href="technical_comparisons.csv">Сравнение моделей и горизонт 30 с</a> · <a href="technical_raw_audit.json">Проверка по ленте</a>.</p>
<h2 id="account">Исполнимая цена следующей попытки</h2>
<p>На 653 сигналах известны результаты обоих действий. В 255 эпизодах одна сторона дала плюс, в остальных 398 прибыльного направления не оказалось. Если задним числом выбирать лучший положительный исход или пропускать сигнал, сумма дополнительных сделок составляет +482,90 USD/oz до пересечений по времени. Постоянный повтор на тех же сигналах дал −216,50, постоянный разворот −204,10. Прогноз наличия прибыльной стороны у прежних полей имел AUC 0,662, прогноз направления на 255 односторонних исходах — 0,442. Деревья этих двух классификаторов полностью игнорировали старое и исправленное смещение. <a href="potential.csv">Потенциал по сигналам</a> · <a href="model_scores.csv">Качество прогнозов</a>.</p>
<p>В таблице учтены первая сделка, занятость одного места и исполнение одного дополнительного контракта. R равен половине исходной ширины коридора с минимумом 0,30 USD/oz. Защита новой позиции составляет 1R, цель 2R, общий плановый лимит серии 3R. Для обеих сторон используются наблюдаемые bid/ask с нулевой дополнительной комиссией. Второй столбец с результатом увеличивает задержку входа, активации защиты и исполнения выхода новой попытки до 250 мс. Первая сделка и момент выбора фиксированы.</p>
RESULTS
<p><small>Добавка в USD/oz сверх завершения игры после стопа. Для каждого правила оставлены дни с полными исходами при обеих задержках и у контроля. По умолчанию используется майский порог, выбранный по денежному итогу среди 0R, 0,125R, 0,25R и полного пропуска. Мягкая диагностическая граница определена по верхней пятой части майских прогнозов. Она не навязывает одинаковую частоту сделок на поздних датах.</small></p>
<figure><a href="latency.png"><img src="latency.png" alt="Средняя прибавка за день и интервалы по дням при двух задержках"></a><figcaption>Интервалы получены повторной выборкой целых дней. Две задержки сравниваются на одинаковых датах внутри каждой строки. <a href="latency_pairs.csv">Полные результаты</a>.</figcaption></figure>
<p>Редкое правило из пяти полей выбрало 13 действий, из которых 12 пришлись на полностью наблюдаемые дни. Все 13 сигналов возникли снаружи стенки. У выбранных эпизодов медианный спред составил 0,214R против 0,457R у других сигналов того же типа. Время от стопа составило 2,69 и 2,55 с соответственно. При более мягком пороге модель сделала 51 дополнительную сделку на 57 полных днях и уступила ожиданию на 19,30 USD/oz. Достаточный запас хода относительно спреда остаётся гипотезой для следующей независимой проверки. <a href="snapshot_profile.csv">Профиль случаев</a> · <a href="snapshot_explanations.csv">Разбор оценок деревьев</a>.</p>
<p>У редкого правила прибавка на вложенных восьми неделях составляет +3,60 и +7,80 USD/oz при двух задержках, на 32 полных датах. На всех 57 полных датах 95%-й интервал средней дневной прибавки равен [−0,093; +0,512] при 100 мс и [−0,028; +0,588] при 250 мс. Эффект допускает ноль. При перестановке действий внутри каждого дня и типа сигнала на 36 днях, где все альтернативы известны, 8,8% перестановок дали результат не ниже редкого правила. <a href="matched_shuffle.csv">Контроль перестановкой</a>.</p>
<h2>Два решения глазами трейдера</h2><div class="grid">
<figure><a href="review/index.html#s03"><img src="review/prefix/s03.png" alt="Секундные снимки 7 июля"></a><figcaption>7 июля три снимка показывали одну пару bid/ask. Внутри между ними менялся ask, а bid удерживался. <a href="review/index.html#s03">Открыть исход</a>.</figcaption></figure>
<figure><a href="review/index.html#s06"><img src="review/prefix/s06.png" alt="Секундные снимки 8 июля"></a><figcaption>8 июля три снимка понижались, между ними произошло 78 изменений лучших цен. <a href="review/index.html#s06">Открыть исход</a>.</figcaption></figure></div>
<p>Сверены исходные 1 110 стопов, 32 подробных префикса и 48 времён достижения технических границ. Изменение задержки воспроизвело все 1 370 прежних ветвей при 100 мс. При 250 мс независимо сверены 1 282 фактических входа и 1 256 выходов. Недостающая поддержка исполнения сохраняется как неизвестный исход. <a href="latency_audit.json">Сверка исполнений</a> · <a href="accounts.csv">Риски последовательного счёта</a> · <a href="tests_poi.log">Профильные тесты</a>.</p>
</main></body></html>"""
    html = html.replace("RESULTS", results).replace("<h2>Два решения глазами трейдера",
                                                     september()+"<h2>Два решения глазами трейдера")
    (OUT/"index.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    main()
