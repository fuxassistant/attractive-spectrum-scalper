"""Render an offline eight-week source calendar and weekly rule comparison."""
from html import escape
import json

import pandas as pd
from .later import OUT


def fmt(value):
    if pd.isna(value):
        return "—"
    if isinstance(value,str):
        return escape(value)
    if int(value)==value:
        return f"{int(value):,}".replace(","," ")
    return f"{value:,.2f}".replace(","," ").replace(".",",").rstrip("0").rstrip(",")


def table(frame,columns):
    head="".join(f"<th>{escape(v)}</th>" for _,v in columns)
    body="".join("<tr>"+"".join(f"<td>{fmt(row[col])}</td>" for col,_ in columns)+"</tr>"
                 for _,row in frame.iterrows())
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def main():
    day=pd.read_csv(OUT/"daily.csv")
    weeks=pd.read_csv(OUT/"weeks.csv")
    results=pd.read_csv(OUT/"weekly_accounts.csv")
    later=pd.read_csv(OUT/"later_results.csv")
    pred=results[results.rule.eq("learned_1")].sort_values("week")
    assert pred.onsets.sum()==674 and pred.common_days.sum()==32
    raw=pd.DataFrame(json.loads((OUT/"raw_integrity.json").read_text()))
    blocks=[]
    for week,g in day.groupby("week"):
        dates=g.head(5)
        labels="".join(f'<span class="{r.status} {escape(str(r.symbol))}" '
                       f'title="{r.date} · {escape(str(r.symbol))} · {fmt(r.origins)} исходных ситуаций">'
                       f'{r.date[8:]}<small>{escape(str(r.symbol)) if pd.notna(r.symbol) else "пропуск"}</small></span>'
                       for r in dates.itertuples())
        total=int(dates.origins.fillna(0).sum())
        blocks.append(f'<div class="wk"><strong>{week[5:]}</strong>{labels}<b>{total}</b></div>')
    def card_h(title,body):
        return f"<section><h2>{title}</h2>{body}</section>"
    calendar=card_h("Восемь недель POI",
       "<p>Каждая строка начинается в понедельник. Пять ячеек соответствуют будням, число справа показывает число исходных ситуаций. Первая и последняя сессии — 6 июля и 28 августа 2026. Восемь календарных недель закончились 30 августа. В модель вошли 39 из 40 будних дат, 674 ситуации. 31 июля лежит в промежутке между заказами исходных данных.</p>"
       +"".join(blocks)+
       "<p>29 июля маршрутизатор по наблюдаемому к открытию Лондона объёму сменил контракт GCQ6 на GCZ6. Предыдущее закрытие за границей смены символа требует собственной маски. Абсолютные цены двух контрактов могут расходиться. В окне 17 допущенных дней GCQ6 и 22 GCZ6. Обучение прежних моделей завершалось до этого окна, сам поздний период уже использовался при разработке.</p>"
       "<p><a href='weeks.csv'>Итоги недель</a> · <a href='daily.csv'>Дневная сверка</a> · <a href='calendar_candidates.csv'>Все предыдущие интервалы по восемь недель</a></p>")
    checks=card_h("Из ленты в то, что видит модель",
       "<p>Сверены SHA-256 всех 39 файлов котировок и всех 39 торговых лент с манифестами. Во всех 2 948 439 секундах совпали наличие поддержки и сохранённые bid/ask при чтении последней публикации к моменту решения. Отличающиеся последовательные публикации могут иметь один receive timestamp. В книге сохраняется последняя согласованная группа, а проблемные группы на общем времени исключаются. Совпадение времён отдельных сделок сохраняет их раздельные объёмы.</p>"
       "<p>178 431 773 исходных публикаций BBO, 2 882 880 повторений receive timestamp, 2 606 публикаций без допустимого спреда или валидной книги. Из 3 324 176 отдельных принтов получено 4 807 975 контрактов. В 6 436 окнах по 60, 300 и 1 800 секунд и от открытия Лондона самостоятельно пересчитаны взвешенные по исполненному объёму VWAP и стандартное отклонение. Максимальные расхождения с кэшем — 4,54×10<sup>−10</sup> и 4,31×10<sup>−7</sup> USD/oz соответственно. В пятиминутных окнах суммы объёмов совпали точно.</p>"
       "<p>У всех 674 эпизодов подтверждены координаты текущей средней цены, геометрия диапазона и непрерывный сегмент последних 900 секунд. В 34 случаях последней публикации котировки было больше секунды, максимальный возраст 4,338 с. По контракту кэш допускает до 15 с переноса последней котировки. Плоский участок графика может отражать редкие обновления. 91 секунда кэша сохранила неизвестную цену.</p>"
       +table(raw,[("day","Проверенная дата"),("symbol","Контракт"),("trades","Принты T"),("session_quotes_matched","Сверенные BBO в сессии"),("trade_next_second_if_delayed_to_group","Принты со сменой секунды при F_LAST")])+
       "<p>Для трёх дат заново построена книга из сырых MBO. Все времена публикации сравнивались за исходные сутки, обе цены и оба размера — от 08:00 Лондона до 17:00 Нью-Йорка. Для всех принтов этих суток совпали время получения, цена, размер и сторона. Три принта попали бы в следующую секунду при принудительном ожидании F_LAST вместо фактического receive timestamp отдельной сделки. Рыночный смысл VWAP привязан к явно выбранным часам.</p>"
       "<p><a href='raw_integrity.json'>Источники, хеши и результаты нативной проверки</a></p>")
    labels=[("week","Неделя с"),("onsets","Сигналы"),("dates","Даты"),("unknown","Неизв."),("common_days","Даты пары"),("paired_cash","Правило"),("paired_base","Одна попытка"),("delta","Прибавка")]
    variants=[]
    for (suite,arm),g in results.groupby(["suite","rule"]):
        name=suite+" · "+arm
        variants.append((name,table(g.sort_values("week"),labels)))
    current=next(i for i,(name,_) in enumerate(variants) if name=="5min_l1 · learned_1")
    choose="<label for='rule'>Семейство и правило</label><select id='rule'>"+"".join(
        f'<option value="{i}"'+(" selected" if i==current else "")+f'>{escape(name)}</option>' for i,(name,_) in enumerate(variants))+"</select>"
    panel="".join(f'<div class="result" id="v{i}"'+("" if i==current else " hidden")+f'>{html}</div>' for i,(_,html) in enumerate(variants))
    comparison=card_h("Что дал очередной вход по неделям",
       "<p>Каждый ряд сравнивает правило с единственной исходной попыткой на общих полностью наблюдаемых датах. Счёт допускает одну активную позицию. Базовое правило в пятиминутной и пятнадцатиминутной сериях использует свой набор исходных возможностей. Единицы — сумма USD/oz с учётом объёма, задержка 100 мс. Если полностью наблюдаемых дат для пары нет, в таблице стоит прочерк.</p>"
       "<p>В исходном пятиминутном варианте используется видимый объём на лучшей цене (l1). В вариантах depth задействовано доступное число ценовых уровней. На паре learned_1 и одна попытка наблюдались 32 дня и 562 сигнала. Результаты −160,90 и −158,50 USD/oz, недельные приращения в сумме −2,40 USD/oz. Исторические значения воспроизведены без изменения весов модели.</p>"+choose+panel+
       "<p><a href='weekly_accounts.csv'>Все 232 недельные строки и размер каждой пары</a> · <a href='weekly_prior_gate.csv'>Те же недели с дополнительным входным фильтром прежнего SSL-игрока, 136 строк</a></p>")
    full=pd.read_csv(OUT/"native_40d_results.csv")
    full_rows=full[(full.period=="week")&(full.arm=="semantic")]
    full_total=full[(full.period=="all")&(full.arm=="semantic")].iloc[0]
    assert len(full_rows)==8 and full_total.days==40 and full_total.touches==543
    complete=card_h("Где нашлись все 40 будних дат",
       "<p>Ближайшее полное окно нативных котировок — с 1 июня по 24 июля. Для восьми недель сверены 40 дневных хешей. Прежний POI-игрок покрывает 39 дат этого интервала. За 3 июля отдельно извлечены из исходного MBO 34 699 сделок на 49 353 контракта, при независимой сборке совпали цены и объёмы 966 458 сессионных BBO. У исторического игрока за эту дату отсутствуют входы. Всего его журнал в этом окне содержит 622 исходные ситуации.</p>"
       "<p>Чтобы проверить все 40 дат по одной процедуре, проигран тот же отдельный четвертьчасовой отбор, что и на сентябре. Таблица показывает семантическую тактику после стопа. Возврат цены внутрь разрешает повторить ставку, удержание снаружи разрешает развернуться. Из 2 080 плановых моментов встретились 543 сигнала касания. В 1 383 момента не хватило непрерывной пятиминутной истории с котировками не старше двух секунд. Сюда попали все 52 момента 3 июля.</p>"
       +table(full_rows,[("key","Неделя с"),("days","Дни"),("anchors","Моменты"),("touches","Касания"),("unknown","Неизв."),("common_anchors","Общие моменты"),("known_cash","Известная сумма"),("delta","Прибавка к одной попытке")])+
       "<p>На 2 056 попарно известных моментах получено −403,90 против −205,30 USD/oz. Приращение −198,60, отрицательное во всех восьми неделях. WAIT даёт ноль. Это ретроспективные суммы по диагностическим эпизодам, календарь частично перекрывается с июльско-августовским. Для прежнего игрока есть отдельное сопоставление на полных для пары датах.</p>"
       "<p><a href='native_40d_results.csv'>По дням и неделям для всех правил</a> · <a href='native_window_prior_poi.csv'>Прежний POI на 39 датах</a> · <a href='native_40d_sources.csv'>Источники 40 дат и хеши</a> · <a href='native_40d_recovered_source.json'>Нативная сверка за 3 июля</a> · <a href='native_40d_campaigns.parquet'>Все эпизоды</a></p>")
    later_rows=later[(later.period=="week")&(later.rule=="semantic")].copy()
    late=card_h("Что есть после границы 1 сентября",
       "<p>В доступных заказах GC.FUT есть 13 суточных файлов в трёх раздельных неделях. Они покрывают 2–4, 7–11 и 21–25 сентября. Проверены ZIP-манифесты и хеш каждого члена. Дополнительные архивы и DBN искались в доступных каталогах D:, C:/Users/New/Downloads и C:/Users/New/Documents. Среди 148 проверенных ZIP крупнее 1 МиБ в исследовательских каталогах метаданные членов показали DBN только у пяти исходных заказов этого проекта. На диске также есть XAUUSD и расчётные файлы других проектов. Для расширения исходного нативного игрока на восемь новых недель не хватает данных.</p>"
       "<p>На всех 13 датах заново проигран замороженный отдельный отбор — четвертьчасовой ритм, последняя минутная амплитуда, сжатие, новая проба и рыночный вход. Ранее изученные 2–4 сентября в точности воспроизвели 156 исходных строк. Для остальных 10 дат это первое расширение данной проверки. Исходного набора POI со входами прежнего игрока на эти дни нет.</p>"
       +table(later_rows,[("key","Неделя с"),("dates","Дни"),("anchors","Моменты"),("touches","Касания"),("unknown","Неизв."),("common_anchors","Общие моменты"),("cash_known","Известная сумма"),("paired_delta","Прибавка к одной попытке")])+
       "<p>Общий известный результат тактики поворота при закреплении снаружи и повтора при возврате −184,10 USD/oz. На 658 совпадающих разрешённых моментах прибавка к одной попытке −75,70. При переносе учитываются реальные стороны BBO, доступный верхний объём и нулевая дополнительная комиссия. 258 отметок из 676 принесли ноль из-за отсутствия поддержки для начала игры. У 18 неизвестно исполнение либо последующее развитие выбранной стратегии. Независимый эталон сверил 274 746 начальных публикаций, всего восстановлено 74 372 768. У контракта GCZ6 сохранился instrument_id 41271, транспортный канал изменился с 25 в первой поставке на 22 в двух следующих.</p>"
       "<p><a href='later_results.csv'>Все тактики и даты переноса</a> · <a href='later_integrity.json'>Нативные квитанции и хеши</a> · <a href='later_campaigns.parquet'>Отдельные исходы</a></p>")
    css="""*{box-sizing:border-box}body{background:#f7f6f2;color:#18252b;font:16px/1.55 'Segoe UI',sans-serif;margin:0}main{max-width:1040px;margin:0 auto;padding:26px 24px 65px}header{border-bottom:3px solid #305b68}h1,h2{font-family:Georgia,serif;line-height:1.15}h1{font-size:clamp(30px,5vw,50px);margin:14px 0}h2{font-size:28px;margin-bottom:12px}section{margin-top:32px}p{max-width:90ch}a{color:#176377}.scroll{overflow-x:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;font-size:14px}td,th{border-bottom:1px solid #cfd6d5;padding:7px;text-align:right;white-space:nowrap}th{white-space:normal;line-height:1.25}td:first-child,th:first-child{text-align:left}select{margin:8px 0 14px 10px;padding:6px 10px;max-width:100%}.wk{display:grid;grid-template-columns:64px repeat(5,minmax(32px,1fr)) 40px;max-width:670px;align-items:center;gap:4px;margin-bottom:4px;text-align:center}.wk span{background:#d9e7e4;padding:2px}.wk .GCZ6{background:#dce6f2}.wk .source_gap{background:#efcfbf}.wk small{display:block;font-size:11px}header p{font-size:15px}.wk b{font-variant-numeric:tabular-nums}@media(max-width:540px){main{padding:14px}.wk{grid-template-columns:48px repeat(5,minmax(28px,1fr)) 30px;gap:2px}.wk small{font-size:9px}h2{font-size:23px}}"""
    js="document.querySelector('#rule').addEventListener('change',e=>document.querySelectorAll('.result').forEach(p=>p.hidden=p.id!=='v'+e.target.value))"
    page="<!doctype html><html lang='ru'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>GC · календарь и сверка данных</title><style>"+css+"</style><main><header><a href='../index.html'>К атласу</a><h1>Календарь и качество данных GC</h1><p>39 сессий основного игрока · полный календарь из 40 сессий · отдельный перенос на сентябрь</p></header>"+calendar+checks+comparison+complete+late+"</main><script>"+js+"</script></html>"
    (OUT/"index.html").write_text(page,encoding="utf8")


if __name__=="__main__":
    main()
