"""Atlas of the actual downstream inputs at three decision clocks in eight GC weeks."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from experiments.poi_route_risk.prepare import CACHE, NS
from experiments.poi_persistence.evaluate import LOCAL, LEARN_FEATURES, POSTSTOP_FEATURES
from experiments.poi_persistence.opportunity import snapshots


B = Path("research_results/poi_range_ssl")
P = Path("research_results/poi_persistence")
DEST = Path("research_results/poi_atlas/policy")
START, END = "2026-07-06", "2026-08-31"
RNG = 82917
SIDES = ["side","risk","spread","dist","minute","move","slow_move","vwap","eff","range300",
         "local","macro","contract","rotation","toward","away"]
RETEST = ["age","reclaimed","risk","loss","minute","spread","inside_fraction","deepest",
          "highest","speed","vw60","vw300"]
STAGES={"entry":"Первая заявка","stop":"Первая реакция после стопа","retest":"Новый тест стенки"}
FEATURES={"entry":SIDES,"stop":LEARN_FEATURES+POSTSTOP_FEATURES,"retest":RETEST}
OUTPUTS={"entry":["p_fill","p_win","ssl","geometry"],"stop":["score_same_r","score_flip_r"],
         "retest":["activity","p_same_given_one"]}
TARGETS={"entry":["исполнение","прибыль после исполнения"],"stop":["повтор","разворот"],
         "retest":["есть прибыльная сторона","прежняя сторона при единственном выигрыше"]}
VISUAL={
"entry":{
"side":"Одна и та же траектория допускает два направления заявки. Из-за парного устройства строк табличная медиана стороны 0, хотя фактические заявки имеют только знаки ±1.",
"risk":"У минимума 0,30 срабатывает пол риска. В максимальном примере 6 августа амплитуда последней минуты и расстояние между стенками заметно шире.",
"spread":"Широкая bid/ask-лента читается на графике; в максимальном случае расхождение сторон достигает 0,60 к моменту заказа.",
"dist":"Касание замороженной границы может дать нулевой зазор. При максимуме 4,85 рынок стоит у противоположной стороны коридора.",
"minute":"Часы нарастают линейно даже при разворотах цены. Максимальная отметка соответствует 19:59 UTC, за пределами лондонской дневной активности.",
"move":"На 20 августа один участок имеет −3,60 для продажи и +3,60 для покупки. Экстремумы получены из одной траектории.",
"slow_move":"Оба экстремума ±14,75 соответствуют 7 августа 14:06:18 UTC. Сильное предыдущее падение меняет знак оценки при смене стороны заявки.",
"vwap":"24 августа цена глубоко отошла от пятиминутного VWAP и вернулась вверх. Экстремальные ±9,91 — два прочтения этого же префикса.",
"eff":"В нулевом примере цена двигалась между стенками, но вернулась к исходной отметке. Верхний пример 0,218 близок к порогу отбора 0,22.",
"range300":"В примере с 22,85 большой размах пришёл из более раннего движения. Цена последней минуты уже шла плотнее.",
"local":"Локальный прогноз имеет отдельное значение для каждой стороны; даже его максимум около 0,70 сохраняет значительный вес других исходов.",
"macro":"На экстремальном примере 6 августа движение и возврат к стенке видны до решения. Сам график-префикс не подтверждает дальний исход.",
"contract":"Гистограмма сдвинута к малым вероятностям. На максимальном примере виден единичный рывок с последующим возвратом.",
"rotation":"В максимальном примере 10 июля широкий предшествующий подъём сменяется колебаниями около уровня. Это оценка будущего обхода стенок.",
"toward":"Максимум 24 июля зеркален максимуму away при противоположной заявке того же рынка. Предсказываются касания по пути.",
"away":"Большая оценка хода против заявки сосуществует с колебаниями внутри стенок в её прошлом. Шкала определяется исходной минутной шириной.",
"p_fill":"У выхода есть заметное скопление высоких оценок около 0,80. Ранговая связь с фактом исполнения выражена сильнее, чем с прибылью.",
"p_win":"Большинство оценок лежит ниже 0,30. Сама возможность исполниться зачастую оставляет цену в неблагоприятном положении.",
"ssl":"Медианная оценка чистой ценности отрицательна. Даже максимум остаётся небольшим относительно рисков в карточках тех же заявок.",
"geometry":"На 29 июля минимальные оценки двух вариантов попадают на одну картину. Добавление прогнозов SSL меняет величину, но сохраняет отрицательный знак."},
"stop":{
"side":"Фактические первые исполнения представлены покупками и продажами. Здесь уже отсутствует обязательная парная симметрия исходных заявок.",
"risk":"В широком коридоре положенный риск заметно выше. После закрытия первой позиции его значение остаётся прежним.",
"spread":"Измерение заканчивается на исходной отметке, хотя на цене правее виден весь путь до стопа. Последнее состояние спреда характеризует другая карточка.",
"minute":"Значение фиксируется при первой заявке. Между концом линии минут и правой границей графика успевает пройти первая сделка.",
"move":"В примере с сильным минутным ходом к моменту сигнала направление уже сменилось. Сохранённое смещение относится к отрезку до первой заявки.",
"slow_move":"На минимальном префиксе 15 июля заметен восходящий рывок против исходной продажи. Значение −12,9 осталось неизменным после стопа.",
"vwap":"Минимум −9,91 снова приходится на продажу 24 августа. К моменту нового решения первоначальное отклонение уже историческое.",
"eff":"При минимуме последняя минута первоначального окна вернулась к исходной цене. Затем первая позиция всё же закрылась по стопу.",
"range300":"Максимум отражает прежнее резкое восстановление внутри пяти минут. Сам сигнал после стопа приходится на более позднюю точку.",
"local":"В максимальном примере цена позднее проходит исходную стенку вниз до нового решения. Исходная вероятность 0,633 не пересчитывалась.",
"macro":"Верхний хвост оценок уже, чем на всех исходных заявках. В этот набор попали только исполненные и остановленные позиции.",
"contract":"На случайном префиксе сильное сжатие ожидалось заранее, но цена всё равно дошла до стопа первой покупки.",
"rotation":"Гистограмма оценок сосредоточена около 0,37. Высокая оценка сама по себе совместима с пробоем границы.",
"reclaimed":"Уход снаружи встречается существенно чаще возврата внутрь. Случайный и медианный примеры оба могут иметь ноль.",
"stop_loss_r":"10 июля середина резко рухнула после небольшого диапазона, фактическая потеря достигла 2,60R. Большинство остановок ближе к −1R.",
"seconds_to_fill":"На самом коротком примере 20 августа цена у стенки исполнила заявку за 0,155 с. Верхний хвост вплотную приближается к минутному сроку.",
"seconds_to_stop":"Позиция с минимумом времени закрылась через 0,201 с, тогда как пример 6 августа прожил больше четырёх минут.",
"seconds_to_signal":"Медианный сигнал наступил через 2,63 с. В самом долгом примере до подтверждения прошли разделённые возвратами импульсы.",
"wall_gap_r":"На 4 августа крупный скачок против исходной продажи дал −5,24R относительно стенки; сильный возврат 9 июля дал противоположный знак.",
"deepest_outside_r":"На минимуме сильный уход уже произошёл между стопом и подтверждением. В верхнем примере значение упирается в математический ноль.",
"inside_fraction":"Медиана равна нулю: в коротком промежутке после стопа цена часто остаётся за стенкой на всех доступных отсчётах.",
"speed_6s_r":"4 августа резкий скачок против продажи даёт −5,81R. Такое смещение измеряет также подход к выходу из сделки, если после него прошло менее 6 с.",
"vwap_gap_now_r":"На экстремумах быстрый mid отрывается от более гладкой минутной средней в разные стороны. Ширина разрыва дана в исходном R.",
"spread_now_r":"В худшем примере спред превышает первоначальный R. Ступенчатый ход объясняется дискретной котировкой и неизменным знаменателем.",
"score_same_r":"Медиана −0,385R. Даже максимальная оценка повтора +0,062R расположена в узком правом хвосте.",
"score_flip_r":"Оценки разворота ещё сильнее сосредоточены ниже нуля; максимальный случай заканчивается положительным сигналом модели на 0,118R."},
"retest":{
"age":"При самом медленном примере цена совершает длительный уход и возврат. Подтверждение возникает через 118,72 с, почти на конце двухминутного окна.",
"reclaimed":"Ноль и единица отмечают закрывшийся путь подтверждения. За одним знаком наблюдаются разные траектории подхода.",
"risk":"И при долгом ожидании бюджет в R остаётся заданным геометрией первой заявки. В выборке есть как узкие, так и широкие коридоры.",
"loss":"Убыток −2,60R от 10 июля сохраняется как факт первой попытки. Сам повторный тест здесь длится гораздо дольше быстрого сигнала.",
"minute":"На крайних образцах текущая временная отметка попадает в разные часы UTC. У этой прямой другое начало отсчёта, чем у исходной minute.",
"spread":"Даже при визуально понятном возврате спред может занимать 1,33R. В тесной геометрии большой процент цены уходит на исполнение.",
"inside_fraction":"В медианном примере цена лишь ненадолго заходит внутрь. При максимуме она находится внутри на всех отсчётах, включая повторный тест.",
"deepest":"10 июля минимум уходит до −7,30R до возврата. В верхнем примере минимум остаётся положительным, поскольку отсечение на нуле здесь отсутствует.",
"highest":"При минимальном максимуме цена весь промежуток держится снаружи, а «лучший» для прежней стороны отсчёт всё равно составляет −0,25R.",
"speed":"В экстремальных примерах виден короткий встречный рывок. Изменение вычисляется по шести отсчётам и может быть почти нулевым после длинного теста.",
"vw60":"Минутная средняя следует за быстрым ходом и отстаёт при переломе. В медианном примере цена почти совпадает с ней.",
"vw300":"У минимума −9,21R цена долго расходится с медленным ориентиром. Это геометрия с движущимся средним и малым исходным R.",
"activity":"У прогноза несколько скоплений около 0,28 и 0,38. Наибольшая оценка достигает 0,544, что оставляет большую неопределённость даже в выбранных случаях.",
"p_same_given_one":"Диапазон 0,416–0,668 узок. Отдельные префиксы выглядят направленными, но ранговая связь выхода с правильной стороной на известных случаях почти нулевая."}}
# Name, unit, meaning and the specific interpretation limit used in the card.
META={
"side":("Сторона заявки","знак","Покупка у нижней стенки +1, продажа у верхней −1. После стопа сохраняется сторона первого исполнения.","Одна исходная ситуация даёт две строки до размещения и одну сторону после закрытия."),
"risk":("Исходный размер риска","USD/oz","Половина ширины минутного диапазона mid, минимум 0,30. Для всех решений данного эпизода величина заморожена.","Это расстояние до планового стопа на один лот. Исполнение по книге может увеличить убыток."),
"spread":("Спред при первой заявке","USD/oz","Разность лучшего ask и bid в момент исходного решения. Знак стороны роли не играет.","После стопа сохранено исходное значение. Для текущего спреда в R есть отдельное поле."),
"dist":("Расстояние до предлагаемой стенки","USD/oz","Сторона × (исходный mid − лимит). Нижняя цена округлена вниз до тика, верхняя вверх.","Эта величина помогает оценить доступность исполнения. Нужны также очередь и движение за время доставки."),
"minute":("Время от открытия Лондона","мин","Время исходного решения в минутах от 08:00 по гражданскому времени Лондона.","Часовая метка связана с сессией и обычной ликвидностью. Режим торгов индивидуального участника в ней не наблюдается."),
"move":("Чистый ход за 60 отсчётов","USD/oz","Знак заявки × разность последнего и первого mid на последних 60 секундных отсчётах к первой заявке.","Размах и ход могут расходиться. Движение возвратно-поступательного рынка часто даёт почти нулевой результат."),
"slow_move":("Чистый ход за 300 отсчётов","USD/oz","Знак заявки × смещение mid между крайними точками 300 секундных отсчётов к первой заявке.","Содержит предысторию до формирования минутной амплитуды."),
"vwap":("Отклонение от VWAP 5 минут","USD/oz","Знак заявки × (mid − торговый VWAP 300 с) в исходный момент. В VWAP весом служит объём сделок.","Положительное значение означает расположение по стороне заявки относительно средней цены торгов."),
"eff":("Направленность минутного пути","доля","Модуль чистого минутного смещения делится на сумму модулей секундных шагов mid. При неподвижной цене код возвращает ноль.","Отбор по стагнации заранее ограничивает верхнюю часть диапазона этого признака."),
"range300":("Пятиминутная амплитуда","USD/oz","Максимум mid минус минимум за 300 секундных отсчётов перед первой заявкой.","Один быстрый выброс способен дать тот же размах, что и многократные обороты."),
"local":("Прогноз локального выхода по стороне","P","Вероятность первого закрепления за стороной исходной заявки в ближайшие 5 минут, из SSL-головы. Подтверждение требует 15 секунд.","Положительная оценка локального движения вверх относится к покупке, вниз к продаже. Это выход за расширенную границу, а не прогноз прибыли."),
"macro":("Прогноз крупного хода по стороне","P","Вероятность первого 60-секундного закрепления в сторону заявки до +90 минут за max(5, 2S) USD/oz от исходного mid.","Успех крупного хода может произойти после окончания самой игры."),
"contract":("Прогноз сжатия","P","Вероятность, что ширина минуты, заканчивающейся на +5 минутах, окажется не выше 75% исходной ширины.","Сжатие может наступить после пробоя и стопа. До исхода доступен только прогноз."),
"rotation":("Прогноз обхода двух стенок","P","Вероятность посетить обе исходные стенки по секундному mid до локального подтверждения выхода, до +5 минут.","Ротация относится к пути котировки. Нативная очередь может не исполнить лимит."),
"toward":("Прогноз посещения +1S по стороне заявки","P","Вероятность хотя бы раз уйти на одну масштабную ширину S по стороне заявки к +5 минутам от исходного mid. S = max(0,50, минутная ширина).","Это экскурсия к уровню. Цена в конце пяти минут может вернуться."),
"away":("Прогноз посещения −1S против заявки","P","Вероятность хотя бы раз уйти на одну ширину S против стороны заявки к +5 минутам от исходного mid.","Обе стороны могут быть достигнуты за общий срок."),
"reclaimed":("Цена вернулась внутрь","0/1","1, если подтверждение было на внутренней стороне первоначальной стенки, 0 при подтверждении снаружи.","Публичное событие определено по выдержке секунд. Три отсчёта могут содержать одну котировку."),
"stop_loss_r":("Реальный результат первой попытки","R","Реализованный результат закрытой по стопу позиции, разделённый на первоначальный риск. Он уже известен к подтверждению.","Значение около −1 показывает исполнение близко к плановой защите. Хвост включает спред и движение за задержку."),
"seconds_to_fill":("Время до первого исполнения","с","Между исходным решением и доказанным исполнением пассивной заявки.","Выборка после стопа включает лишь исполненные заявки. Нельзя переносить её распределение на все отправления."),
"seconds_to_stop":("Время в первой позиции","с","От исполнения первоначального лимита до фактического закрытия по стопу.","Короткое время бывает при движении сквозь цену входа."),
"seconds_to_signal":("Время от стопа до подтверждения","с","Интервал от фактического выхода до третьего подтверждающего секундного отсчёта.","Быстрое подтверждение снаружи нередко продолжает тот же ход, который активировал стоп."),
"wall_gap_r":("Положение относительно стенки","R","Знак первого входа × (mid в момент подтверждения − цена исходного исполнения) / R.","Плюс означает внутреннюю сторону у исходной стенки."),
"deepest_outside_r":("Глубина ухода наружу после стопа","R","Минимум ориентированного положения относительно стенки на секундных отсчётах строго после стопа до сигнала. Положительная часть обрезана нулём.","Ноль означает, что на наблюдавшихся отсчётах выхода наружу не было."),
"inside_fraction":("Доля отсчётов внутри","доля","Доля секундных отсчётов строго после стопа до решения с mid внутри или на исходной стенке.","В коротком окне возможны только несколько дробей. Частота секунд не равна доле объёма."),
"speed_6s_r":("Смещение за шесть секунд","R","Знак первого входа × (mid сигнала − mid шестью секундами ранее) / R. Оба отсчёта должны быть в одном сегменте.","Если сигнал пришёл сразу после стопа, часть интервала относится к ещё открытой первой позиции."),
"vwap_gap_now_r":("Текущее отклонение от VWAP минуты","R","Знак первого входа × (mid сигнала − VWAP сделок за 60 секунд) / R.","Отличается и окном, и моментом измерения от замороженного входного vwap."),
"spread_now_r":("Текущий спред в долях риска","R","(ask − bid) на секундной отметке решения / исходный R.","Одинаковая разница котировок имеет больший вес в узком диапазоне."),
"age":("Ожидание нового теста","с","От первого стопа до подтверждения после нового ухода от стенки, возврата и выдержки по одной стороне.","Таймер начинается с фактического закрытия."),
"loss":("Закрытая потеря в исходных R","R","Результат первой закрытой по стопу позиции / исходный R.","Денежная потеря известна. Она не содержит последующее исполнение повтора."),
"deepest":("Самое далёкое положение наружу","R","Минимум ориентированной координаты от первого стопа до нового теста, без отсечения на нуле.","Значение может оставаться положительным, если цена всё окно держалась внутри."),
"highest":("Самое далёкое положение внутри","R","Максимум ориентированной координаты с первого секундного отсчёта после стопа до нового подтверждения.","Давний максимум не обязательно описывает текущее положение."),
"speed":("Смещение за последние шесть отсчётов","R","Текущий нормированный mid минус значение за пять секунд до него, либо в начале окна после стопа, если оно короче.","Название speed обозначает разность положений, без деления на длительность."),
"vw60":("Отклонение от минутного VWAP при тесте","R","Ориентированное отклонение текущего mid от VWAP сделок за 60 секунд / исходный R.","Знак отсчитывается от стороны исходной позиции."),
"vw300":("Отклонение от VWAP пяти минут при тесте","R","Ориентированное отклонение текущего mid от VWAP сделок за 300 секунд / исходный R.","При движении диапазона средняя может оказаться далеко от первоначальной стенки."),
"p_fill":("Вероятность исполнения заявки","P","Выход классификатора 16 деревьев для одной стенки, обученного на известных исполнениях и отказах.","Вероятность относится к заданной задержке, сроку заявки и геометрии."),
"p_win":("Вероятность прибыли после исполнения","P","Выход второго классификатора 16 деревьев, обученного только на исполненных заявках с известным результатом.","Условная вероятность относится к уже исполненной заявке."),
"ssl":("Оценка ценности заявки с прогнозами SSL","USD/oz","P(исполнение) × [P(плюс) × средний выигрыш в R + P(прочее) × средний проигрыш в R] × R. Средние выплаты обучены в апреле–мае.","Для отправки заявки сравниваются две стороны и ноль."),
"geometry":("Оценка ценности заявки по геометрии","USD/oz","Та же оценка на двух головах, использующих первые десять полей без прогнозов SSL.","Контроль использует те же определения целей и выплат."),
"score_same_r":("Ценность повторного входа","R","Выход отдельного регрессора для дополнительной прибыли повтора в исходную сторону относительно завершения игры.","Если обе оценки неположительны, политика ждёт."),
"score_flip_r":("Ценность разворота","R","Оценка дополнительной прибыли от открытия противоположной стороны в момент того же сигнала.","Это отдельный регрессор. Число не является вероятностью движения."),
"activity":("Вероятность прибыльной стороны","P","Оценка события, что хотя бы одна из двух фиксированных тактик после повторного теста приносит положительное приращение.","Обе будущие сделки нужны для метки. В момент решения доступны лишь рыночные данные."),
"p_same_given_one":("Вероятность прежней стороны при одном выигрыше","P","Вероятность выигрыша прежнего направления при условии, что ровно одна сторона приносит прибыль.","Условие является обучающим таргетом. В рабочем решении оно не известно и оценивается отдельным фильтром активности."),
}


def definitions(stage,col):
    if stage=="retest" and col=="minute":
        return ("Минута суток UTC","мин","UTC-минута текущего подтверждения, включая доли минуты.","Время отсчитывается от полуночи UTC. При первой заявке поле minute имело другую точку отсчёта.")
    if stage=="retest" and col=="spread":
        return META["spread_now_r"]
    return META[col]


def period(d):
    return d.date.ge(START)&d.date.lt(END)


def digest(seed):
    return int.from_bytes(hashlib.sha256(seed.encode()).digest()[:4],"big")


def binary_target(y,mask):
    return np.where(mask,np.asarray(y,dtype=float),np.nan)


def datasets():
    fill=pd.read_parquet(B/"fills.parquet").query("latency_ms==100")
    market=fill[["episode_id","low","high","seg","width"]].copy()
    single=pd.read_parquet(B/"single_paths.parquet").query("eligible").merge(market,on="episode_id",validate="many_to_one")
    single["cut"]=single.visit_ns
    single["wall"]=np.where(single.side==1,single.low,single.high)
    single["fill_ns"]=-1; single["stop_ns"]=-1
    single["y1"]=binary_target(single.filled,single.filled.ge(0))
    single["y2"]=binary_target(single.pnl.gt(0),single.filled.eq(1)&single.pnl.notna())
    sm=joblib.load(B/"single_models.joblib")
    entry_models=[]
    for col,head in (("p_fill","fill"),("p_win","win_after_fill")):
        m=sm["models"][("ssl",head)]
        assert m["fields"]==SIDES
        single[col]=m["model"].predict_proba(single[SIDES])[:,1]
        entry_models.append(m["model"])
    np.testing.assert_allclose(single.ssl,single.p_fill*(single.p_win*sm["gain_r"]+(1-single.p_win)*sm["loss_r"])*single.risk)
    basic_probs=[]
    for key in ("fill","win_after_fill"):
        rec=sm["models"][("geometry",key)]
        assert rec["fields"]==SIDES[:10]
        basic_probs.append(rec["model"].predict_proba(single[rec["fields"]])[:,1])
    pfill,pwin=basic_probs
    np.testing.assert_allclose(single.geometry,pfill*(pwin*sm["gain_r"]+(1-pwin)*sm["loss_r"])*single.risk)
    paths=pd.read_parquet(P/"paths.parquet").query("latency_ms==100")
    selected=paths[paths.rule.eq("signal_same_1")]
    frames=pd.read_parquet(P/"features_at_signal.parquet").query("latency_ms==100")
    join=["date","episode_id","side","decision_ns"]
    stop=frames.merge(selected[join+["risk","visit_ns","fill_ns","initial_end_ns","paid","initial_exit_px","incremental_pnl"]]
                      .rename(columns={"paid":"wall","initial_end_ns":"stop_ns","risk":"risk_check"}),on=join,validate="one_to_one")
    np.testing.assert_allclose(stop.risk,stop.risk_check)
    stop=stop.merge(paths[paths.rule.eq("signal_flip_1")][["episode_id","incremental_pnl"]].rename(columns={"incremental_pnl":"flip"}),
                    on="episode_id",validate="one_to_one").merge(market,on="episode_id",validate="one_to_one")
    stop["cut"]=stop.decision_ns
    stop["y1"]=stop.incremental_pnl/stop.risk; stop["y2"]=stop.flip/stop.risk
    action=joblib.load(P/"activity_models.joblib")
    assert action["feature_names"]==FEATURES["stop"] and action["train_end_exclusive"]=="2026-06-01"
    stop_models=[]
    for name,di in (("score_same_r",1),("score_flip_r",-1)):
        models,_=action["estimators"][di]; m,fields=models["learned_1"]
        assert fields==FEATURES["stop"]
        stop_models.append(m);stop[name]=m.predict(stop[fields])
    scored=pd.read_parquet(P/"score_at_signal.parquet").query("latency_ms==100 and rule=='learned_1'")
    saved=stop[period(stop)].merge(scored,on=["episode_id","decision_ns"],validate="one_to_one",suffixes=("","_saved"))
    for c in ("score_same_r","score_flip_r"):
        np.testing.assert_allclose(saved[c],saved[c+"_saved"])
    rt=snapshots()
    np.testing.assert_allclose(rt.risk,rt.risk_input)
    rt=rt.merge(fill[["episode_id","low","high","width","visit_ns","fill_ns","exit_px"]],on="episode_id",validate="one_to_one")
    rt=rt.rename(columns={"paid":"wall","cut_ns":"cut","exit_ns":"stop_ns","exit_px":"initial_exit_px"})
    valid=rt[["same","flip"]].notna().all(axis=1)
    one=rt.same.gt(1e-8)^rt.flip.gt(1e-8)
    rt["y1"]=binary_target(rt[["same","flip"]].max(axis=1).gt(1e-8),valid)
    rt["y2"]=binary_target(rt.same.gt(1e-8),valid&one)
    retest_models=[]
    for c,y in (("activity","y1"),("p_same_given_one","y2")):
        train=rt.split.eq("cal")&rt[y].notna()
        m=HistGradientBoostingClassifier(max_iter=12,max_leaf_nodes=3,min_samples_leaf=24,l2_regularization=3,early_stopping=False,random_state=711)
        m.fit(rt.loc[train,RETEST],rt.loc[train,y]);rt[c]=m.predict_proba(rt[RETEST])[:,1]
        retest_models.append(m)
    compare=rt[period(rt)].merge(pd.read_parquet(P/"opportunity_gate_predictions.parquet"),on="episode_id",
                                 validate="one_to_one",suffixes=("","_saved"))
    for c in OUTPUTS["retest"]:
        np.testing.assert_allclose(compare[c],compare[c+"_saved"])
    return {k:(f[period(f)].sort_values(["date","cut","side"]).reset_index(drop=True),m) for k,f,m in
            (("entry",single,entry_models),("stop",stop,stop_models),("retest",rt,retest_models))}


@lru_cache(maxsize=40)
def day(date):
    g=pd.read_parquet(CACHE/date/"seconds.parquet",columns=["t","seg","bid","ask","vw60","vw300"])
    # Retain the bounds of the rolling series. Charts below only slice through their public cutoff.
    g["mid"]=(g.bid+g.ask)*.5
    g["spread"]=g.ask-g.bid
    for w in (60,300):
        m=g.mid.groupby(g.seg,sort=False)
        g[f"move{w}"]=m.diff(w-1)
        hi=m.transform(lambda a:a.rolling(w).max()); lo=m.transform(lambda a:a.rolling(w).min())
        g[f"range{w}"]=hi-lo
    path=g.mid.diff().abs().rolling(59).sum()
    g["eff"]=(g.move60.abs()/path).where(path.gt(0),0.)
    return g


def asof(g,ns):
    return g.t.to_numpy().searchsorted(ns,side="right")-1


def check_values(stage,d):
    checks={}
    def add(col,actual,expected):
        actual=np.asarray(actual,dtype=float);expected=np.asarray(expected,dtype=float)
        if not np.array_equal(np.isfinite(actual),np.isfinite(expected)):
            raise ValueError(f"Missing-value mismatch {stage}/{col}")
        err=float(np.nanmax(abs(actual-expected))) if np.isfinite(actual).any() else 0.
        if err>2e-6: raise AssertionError((stage,col,err))
        n,old=checks.get(col,(0,0.));checks[col]=(n+actual.size,max(old,err))
    f=pd.read_parquet(B/"forecast_index.parquet").reset_index()
    ids=f.set_index("episode_id")["index"]
    with np.load(B/"probabilities.npz") as raw:
        probs={k:raw[k] for k in ["ssl_E0","ssl_E1","ssl_E2","ssl_E3","ssl_L1","ssl_L2"]}
    assert d.cut.ge(d.visit_ns).all()
    for date,grp in d.groupby("date"):
        s=day(date)
        idx=asof(s,grp.visit_ns); cur=asof(s,grp.cut)
        assert np.array_equal(s.t.to_numpy()[idx],grp.visit_ns)
        assert np.array_equal(s.t.to_numpy()[cur],grp.cut)
        assert np.array_equal(s.seg.to_numpy()[cur],grp.seg)
        di=grp.side.to_numpy();rr=grp.risk.to_numpy();wall=grp.wall.to_numpy()
        add("risk",rr,np.maximum(.30,s.range60.to_numpy()[idx]*.5))
        if stage in ("entry","stop"):
            clock=pd.Timestamp(date+" 08:00",tz="Europe/London").value
            add("minute",grp.minute,(grp.visit_ns-clock)/(60*NS))
            add("spread",grp.spread,s.spread.to_numpy()[idx])
            for c,v in (("move","move60"),("slow_move","move300"),("eff","eff"),("range300","range300")):
                base=s[v].to_numpy()[idx]
                add(c,grp[c],base*di if c in ("move","slow_move") else base)
            add("vwap",grp.vwap,di*(s.mid.to_numpy()[idx]-s.vw300.to_numpy()[idx]))
            ix=ids.loc[grp.episode_id].to_numpy()
            for j,name in enumerate(["local","macro","contract","rotation"]):
                slot=np.where(di==1,2,0) if j<2 else (0 if j==2 else 1)
                add(name,grp[name],probs[f"ssl_E{j}"][ix,slot])
            if stage=="entry":
                add("dist",grp.dist,di*(s.mid.to_numpy()[idx]-wall))
                up=probs["ssl_L1"][ix,1,2:].sum(axis=-1);down=probs["ssl_L2"][ix,1,2:].sum(axis=-1)
                add("toward",grp.toward,np.where(di==1,up,down));add("away",grp.away,np.where(di==1,down,up))
        if stage in ("stop","retest"):
            assert (grp.visit_ns<grp.fill_ns).all() and (grp.fill_ns<=grp.stop_ns).all() and (grp.stop_ns<grp.cut).all()
            add("stop_loss_r" if stage=="stop" else "loss",grp["stop_loss_r" if stage=="stop" else "loss"],
                di*(grp.initial_exit_px-wall)/rr)
            for i,r in enumerate(grp.itertuples()):
                end=cur[i];left=s.t.to_numpy().searchsorted(r.stop_ns,side="right")
                z=(s.mid.to_numpy()[left:end+1]-r.wall)*r.side/r.risk
                assert len(z)>0 and (s.seg.to_numpy()[left:end+1]==r.seg).all()
                if stage=="stop":
                    add("seconds_to_fill",r.seconds_to_fill,(r.fill_ns-r.visit_ns)/NS)
                    add("seconds_to_stop",r.seconds_to_stop,(r.stop_ns-r.fill_ns)/NS)
                    add("seconds_to_signal",r.seconds_to_signal,(r.cut-r.stop_ns)/NS)
                    add("wall_gap_r",r.wall_gap_r,z[-1])
                    add("deepest_outside_r",r.deepest_outside_r,min(0.,z.min()))
                    add("speed_6s_r",r.speed_6s_r,(s.mid.iat[end]-s.mid.iat[end-6])*r.side/r.risk)
                    add("vwap_gap_now_r",r.vwap_gap_now_r,(s.mid.iat[end]-s.vw60.iat[end])*r.side/r.risk)
                    add("spread_now_r",r.spread_now_r,s.spread.iat[end]/r.risk)
                    add("inside_fraction",r.inside_fraction,np.mean(z>=-1e-8))
                    add("reclaimed",r.reclaimed,int(r.signal=="reclaim"))
                else:
                    add("age",r.age,(r.cut-r.stop_ns)/NS)
                    add("reclaimed",r.reclaimed,int(r.state=="reclaim"))
                    add("minute",r.minute,(r.cut%(86400*NS))/(60*NS))
                    add("spread",r.spread,s.spread.iat[end]/r.risk)
                    add("inside_fraction",r.inside_fraction,np.mean(z>=0.))
                    add("deepest",r.deepest,z.min());add("highest",r.highest,z.max())
                    add("speed",r.speed,z[-1]-z[max(0,len(z)-6)])
                    for name in ("vw60","vw300"):
                        add(name,getattr(r,name),r.side*(s.mid.iat[end]-s[name].iat[end])/r.risk)
    return {k:{"n":int(n),"max_abs":v} for k,(n,v) in checks.items()}


def importance(stage,d,models):
    """Outcomes only in evaluation; permute one actual input within the same trading date."""
    out={}
    for j,m in enumerate(models):
        y=d[f"y{j+1}"]
        subset=d[y.notna()].reset_index(drop=True)
        x=subset[FEATURES[stage]].copy()
        y=subset[f"y{j+1}"].to_numpy()
        if hasattr(m,"predict_proba"):
            predict=lambda X:m.predict_proba(X)[:,1]
        else:
            predict=m.predict
        base=(predict(x)-y)**2
        groups=[g.index.to_numpy() for _,g in subset.groupby("date")]
        for c in x:
            rng=np.random.default_rng(digest(stage+c))
            v=x[c].to_numpy().copy()
            losses=[]
            for _ in range(8):
                shuffled=v.copy()
                for ix in groups: shuffled[ix]=rng.permutation(v[ix])
                x[c]=shuffled
                losses.append(np.mean((predict(x)-y)**2-base))
            x[c]=v
            corr=subset[c].corr(subset[f"y{j+1}"],method="spearman") if subset[c].nunique()>1 else np.nan
            out[(c,j)]=(float(np.mean(losses)),float(corr),len(y))
        for c in OUTPUTS[stage]:
            corr=subset[c].corr(subset[f"y{j+1}"],method="spearman") if subset[c].nunique()>1 else np.nan
            out[(c,j)]=(np.nan,float(corr),len(y))
    return out


def selection(d,stage,col):
    vals=d[col].dropna()
    med=(vals-vals.median()).abs()
    rng=np.random.default_rng(digest(str(RNG)+stage+col))
    # Random draws among ties prevent one binary extreme from always pointing at the first day.
    pool=[vals.index[vals==vals.min()], med.index[med==med.min()], vals.index[vals==vals.max()], vals.index]
    used=set(); result=[]
    for ids in pool:
        ids=np.array([i for i in ids if i not in used]) if any(i not in used for i in ids) else np.asarray(ids)
        chosen=int(rng.choice(ids));used.add(chosen);result.append(chosen)
    return result


def dynamic(stage,col,sub,r):
    """Series defined from prefix only. Frozen SSL and position metadata are snapshot-only."""
    t=sub.t.to_numpy();mid=sub.mid.to_numpy()
    orient=r.side;wall=r.wall;risk=r.risk
    setup=stage=="entry" or (stage=="stop" and col in LOCAL)
    if setup:
        if col=="spread": return sub.spread.to_numpy()
        if col in ("move","slow_move"):return sub["move60" if col=="move" else "move300"].to_numpy()*orient
        if col=="vwap":return (mid-sub.vw300.to_numpy())*orient
        if col in ("eff","range300"):return sub[col].to_numpy()
        if col=="risk":return np.maximum(.30,sub.range60.to_numpy()*.5)
        if col=="dist":return (mid-wall)*orient
        if col=="minute":return (t-pd.Timestamp(r.date+" 08:00",tz="Europe/London").value)/(60*NS)
        return None
    if col in ("spread","spread_now_r"): return sub.spread.to_numpy()/risk
    if col in ("vw60","vwap_gap_now_r","vw300"):
        return (mid-sub["vw300" if col=="vw300" else "vw60"].to_numpy())*orient/risk
    if col in ("age","seconds_to_signal"): return np.where(t>r.stop_ns,(t-r.stop_ns)/NS,np.nan)
    if col=="minute": return (t%(86400*NS))/(60*NS)
    z=(mid-wall)*orient/risk
    if col=="wall_gap_r":return z
    if col=="speed_6s_r":
        v=np.full(len(z),np.nan);v[6:]=z[6:]-z[:-6];return v
    in_window=t>r.stop_ns
    zz=z[in_window]
    v=np.full(len(z),np.nan)
    if col=="deepest_outside_r":v[in_window]=np.minimum(0,np.minimum.accumulate(zz))
    elif col=="highest":v[in_window]=np.maximum.accumulate(zz)
    elif col=="deepest":v[in_window]=np.minimum.accumulate(zz)
    elif col=="inside_fraction":v[in_window]=np.cumsum(zz>=(-1e-8 if stage=="stop" else 0.))/np.arange(1,len(zz)+1)
    elif col=="speed":v[in_window]=zz-zz[np.maximum(0,np.arange(len(zz))-5)]
    else:return None
    return v


def fmt(x):
    if not np.isfinite(x):return "—"
    if abs(x)<5e-8:return "0"
    if abs(x)>100:return f"{x:.2f}".rstrip("0").rstrip(".")
    if abs(x)>1 or x==0:return f"{x:.3f}".rstrip("0").rstrip(".") or "0"
    return f"{x:.4f}".rstrip("0").rstrip(".")


def utc(ns):
    return pd.Timestamp(int(ns),tz="UTC").strftime("%H:%M:%S")


def plot_card(stage,col,d,indices):
    from matplotlib.ticker import MaxNLocator
    name,unit,meaning,limit=definitions(stage,col)
    fig=plt.figure(figsize=(11.2,6.4),facecolor="#fbfaf7")
    grid=fig.add_gridspec(4,2,left=.075,right=.955,bottom=.067,top=.865,hspace=.58,wspace=.235,
                          height_ratios=[2,1.22,2,1.22])
    examples=[]
    tags=["Минимум","Медианная строка","Максимум","Случайная строка"]
    for i,(tag,ix) in enumerate(zip(tags,indices)):
        r=d.iloc[ix]
        row,which=divmod(i,2)
        price=fig.add_subplot(grid[2*row,which]); trace=fig.add_subplot(grid[2*row+1,which])
        s=day(r.date);g=s[(s.t<=r.cut)&(s.t>=min(r.cut-140*NS,r.visit_ns-90*NS))]
        if col in ("move","slow_move","vwap","range300","eff","vw300"):
            g=s[(s.t<=r.cut)&(s.t>=r.visit_ns-300*NS)]
        g=g[g.seg==r.seg]
        x=(g.t.to_numpy()-r.cut)/NS
        mid=g.mid.to_numpy()
        # All lines use deviations in USD from the annotated *actual* frozen wall.
        price.fill_between(x,g.bid.to_numpy()-r.wall,g.ask.to_numpy()-r.wall,color="#b6c4cd",alpha=.48,linewidth=0)
        price.plot(x,mid-r.wall,color="#223f51",lw=1.0)
        price.axhline(0,color="#7d4a35",lw=.9)
        if col in ("contract","rotation","range300","local","toward","away","risk","macro","highest","deepest"):
            other=r.high if r.side==1 else r.low
            price.axhline(other-r.wall,color="#947e63",alpha=.8,ls="--",lw=.85)
        if col in ("vwap","vw300","vw60","vwap_gap_now_r"):
            vw="vw60" if col in ("vw60","vwap_gap_now_r") else "vw300"
            price.plot(x,g[vw].to_numpy()-r.wall,lw=1.0,color="#9b5926")
        if stage!="entry":
            for t,c in ((r.visit_ns,"#6e7087"),(r.stop_ns,"#ac4844")):
                price.axvline((t-r.cut)/NS,lw=.95,color=c,ls=":")
            price.scatter((r.fill_ns-r.cut)/NS,0,color="#2b8174",s=16,zorder=4)
            price.scatter((r.stop_ns-r.cut)/NS,r.initial_exit_px-r.wall,color="#ac4844",s=15,zorder=4)
        price.axvline(0,lw=.8,color="#214b53")
        price.set_title(f"{tag}   {fmt(r[col])} {unit}    ·    {r.date[5:]} {utc(r.cut)} UTC",loc="left",fontsize=9)
        side="покупка" if r.side==1 else "продажа"
        price.text(.014,.955,f"{side}  ·  стенка {r.wall:.2f}",va="top",transform=price.transAxes,fontsize=7,
                   bbox={"facecolor":"white","edgecolor":"none","alpha":.72,"pad":1})
        price.set_ylabel("От стенки, $/oz",fontsize=8)
        price.set_xlim(min(x.min(),(r.fill_ns-r.cut)/NS) if stage!="entry" else x.min(),1)
        price.tick_params(axis="x",bottom=False,labelbottom=False)
        feature_end=r.visit_ns if stage=="stop" and col in LOCAL else r.cut
        g=g[g.t<=feature_end]
        z=dynamic(stage,col,g,r)
        if z is not None and np.isfinite(z).any():
            x2=(g.t.to_numpy()-r.cut)/NS
            trace.plot(x2,z,color="#297c75",lw=1)
            trace.scatter([x2[-1]],[r[col]],s=15,color="#174b46",zorder=3)
            # At post-stop clocks gaps until the decision signal are intentionally blank for frozen inputs.
            trace.set_xlim(price.get_xlim())
            if stage!="entry" and col in ("age","seconds_to_signal","deepest_outside_r","deepest","highest","inside_fraction","speed"):
                trace.set_xlim(max(x.min(),(r.stop_ns-r.cut)/NS-1.5),.4)
            trace.set_ylabel(unit,fontsize=8)
            trace.set_xlabel("Секунды до решения",fontsize=7,labelpad=0)
        else:
            points=d[col].dropna().to_numpy()
            if np.unique(points).size<=8:
                uniq,counts=np.unique(points,return_counts=True)
                w=.4 if len(uniq)<2 else np.min(np.diff(uniq))*.42
                trace.bar(uniq,counts/len(points)*100,width=w,color="#99b5ac")
            else:
                trace.hist(points,bins=24,weights=np.full(len(points),100/len(points)),color="#99b5ac")
            trace.axvline(r[col],lw=2,color="#874735")
            trace.set_ylabel("% строк",fontsize=7)
            trace.set_xlabel(f"Распределение на этой стадии за 8 недель · {unit}",fontsize=7,labelpad=0)
        for ax in (price,trace):
            ax.yaxis.set_major_locator(MaxNLocator(3))
            ax.tick_params(labelsize=7,pad=1,length=2)
            ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",alpha=.13)
        examples.append(dict(stage=stage,feature=col,category=tag,episode_id=r.episode_id,
                             visit_ns=int(r.visit_ns),cutoff_ns=int(r.cut),feature_ns=int(feature_end),date=r.date,
                             side=int(r.side),wall=float(r.wall),value=float(r[col]),unit=unit))
    fig.suptitle(f"{name}     {col}",x=.075,y=.986,ha="left",fontsize=15,color="#173949")
    fig.text(.075,.924,STAGES[stage]+"    ·    GC, 100 мс    ·    линия цены — mid, лента — bid/ask, ноль — стенка",
             fontsize=9,color="#525147")
    dest=DEST/"figures"/f"{stage}__{col}.png"
    fig.savefig(dest,dpi=115,facecolor=fig.get_facecolor());plt.close(fig)
    return examples


STAGE_COPY={
"entry":"Две строки на допущенную ситуацию, по одной для покупки и продажи. В каждом примере кандидат определяется до прихода заявки. Показаны конкурирующие входы, а не только заявки, выбранные политикой.",
"stop":"Одна строка на первое подтверждение после фактического стопа. Столбцы исходной заявки заморожены в прежнем времени. Красная пунктирная отметка — стоп, тёмная вертикаль справа — сигнал. Для подтверждённого возврата и ухода использована первичная задержка 100 мс.",
"retest":"Публичный сигнал после ухода от стенки, нового касания и трёх секунд выдержки. Из нескольких потенциально пересекающихся серий оставлены заранее зарезервированные 15-минутные окна. Модель получает отдельное состояние в этом новом моменте.",
}


def information_text(stage,col,importance_row):
    if col in OUTPUTS[stage]:
        return "Промежуточный выход. Ниже дана ранговая связь с обеими фактическими целями. Для самого выхода перестановка входного столбца не определена."
    text=[]
    for j in (0,1):
        change,rho,n=importance_row[(col,j)]
        metric="MSE в R²" if stage=="stop" else "Brier"
        if abs(change)<.00005: term="почти без изменения"
        elif change>0: term="при перемешивании ошибка росла"
        else: term="при перемешивании ошибка снижалась"
        text.append(f"{TARGETS[stage][j].capitalize()} — {term} (Δ {metric} {change:+.4f}, n={n}).")
    return " ".join(text)


def render(allstats,examples,counts):
    style="""*{box-sizing:border-box}body{margin:0 auto;max-width:1100px;padding:25px clamp(14px,4vw,45px);font:16px/1.5 Segoe UI,Arial,sans-serif;color:#213744;background:#fdfcf9}
    h1,h2,h3{line-height:1.2}h2{margin-top:2.4em;font-size:1.55em}article{margin:26px 0 44px;border-top:1px solid #c6c9bc;padding-top:10px}
    article p{margin:6px 0}a{color:#11615c}code{color:#6c4932;font:14px Consolas,monospace}img{width:100%;height:auto;background:#faf9f7}
    details{padding:6px 0}.stats{font-size:14px;color:#43514b}.toc{display:flex;flex-wrap:wrap;gap:.3em .85em}.toc a{font:13px Consolas,monospace}
    .anchor{font-size:13px}header{border-bottom:2px solid #316e65}td,th{text-align:left;padding:3px 7px}table{border-collapse:collapse;font-size:.88em}tr{border-bottom:1px solid #dedfd6}"""
    content=['<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Признаки решения у стенки GC</title><style>'+style+'</style><body>',
        '<header id="top"><a href="../index.html">К общему атласу</a> · <a href="../base/index.html">Рыночные входы GRU и контекст POI</a><h1>Признаки решения у стенки GC</h1><p>6 июля — 30 августа 2026 года. На карточке каждого входа — четыре реальные ситуации с видимым прошлым, границей решения и числом, которое получает модель.</p></header>',
        '<p>До стопа сторона задаётся предполагаемым ордером, после стопа — первичным исполнением. Положительный ориентированный ход соответствует исходной стороне. На графиках цена показана в обычном направлении и в USD/oz от подписанной абсолютной стенки. Отдельно указаны модельные единицы R и вероятности P.</p>',
        '<p>Минимум и максимум точные по конечным значениям выборки. Для медианы взята ближайшая реальная строка. При совпадениях выбор из равных и случайный пример закреплены сидом 82917 и именем поля. Для динамической величины нижняя панель восстанавливает её ход из доступного префикса. Для дискретного состояния или модельного прогноза она показывает распределение доступных значений с выделенным случаем. При позднем сигнале кривая замороженного входа заканчивается в прежнем моменте; каналы POI и SSL ниже относятся к первоначальной ситуации.</p>',
        '<p>Δ ошибки получена восемью перестановками одного поля внутри торгового дня при фиксированных моделях. Для целочисленного индикатора и связанных полей перестановка может создавать редкие сочетания. Spearman ρ показывает описательную однофакторную связь на известных исходах. Вклад поля зависит от остальных входов и не доказывает причинное влияние. Выигрыш и размер изменения на этой восьминедельной выборке нельзя трактовать как торговую доходность. Деревья работают с NaN непосредственно. Двоение размерности за счёт масок относится к исходной GRU.</p>',
        '<p><a href="features.csv">Все метрики</a> · <a href="weekly.csv">Распределение каждого поля по восьми неделям</a> · <a href="examples.csv">Квитанции примеров</a> · <a href="lineage.json">Проверка значений и часов</a> · <a href="visual_review.md">Наблюдения по графикам</a></p>']
    for stage in STAGES:
        group=allstats[allstats.stage==stage]
        content.append(f'<h2><a href="#s-{stage}">{STAGES[stage]}</a></h2><div class="toc">')
        for r in group.itertuples():
            content.append(f'<a href="#{stage}-{r.feature}">{r.feature}</a>')
        content.append('</div>')
    for stage in STAGES:
        content.append(f'<section id="s-{stage}"><h2>{STAGES[stage]}</h2><p>{STAGE_COPY[stage]} В этом окне {counts[stage]["rows"]} строк, {counts[stage]["dates"]} дат. Волны в исходной цене показаны на секундной сетке; субсекундное исполнение отмечено отдельной точкой.</p>')
        for r in allstats[allstats.stage==stage].itertuples():
            base=f"figures/{stage}__{r.feature}.png"
            label="Вход" if r.role=="input" else "Промежуточный выход"
            same=r.feature in LOCAL and stage=="stop"
            source=f' Снимок хранится с <a href="#entry-{r.feature}">первой заявки</a>.' if same else ""
            content.append(f'<article id="{stage}-{r.feature}"><h3>{r.name} <code>{r.feature}</code></h3><p class="stats">{label} · {r.unit}{source}</p><p>{r.definition} {r.caution}</p>'
                f'<p class="stats">Минимум {fmt(r.minimum)} · медиана {fmt(r.median)} · максимум {fmt(r.maximum)} · P05/P95 {fmt(r.q05)} / {fmt(r.q95)} · пропуски {r.missing}/{r.n} · различных значений {r.unique} (с точностью 1e−8).</p>'
            f'<p>{VISUAL[stage][r.feature]}</p><p>{r.assessment}</p><p class="stats">Ранговая связь с целями «{TARGETS[stage][0]}» и «{TARGETS[stage][1]}» составила {fmt(r.rho1)} и {fmt(r.rho2)}.</p>'
                f'<a href="{base}"><img loading="lazy" src="{base}" width="1288" height="736" alt="Четыре рыночных префикса для {r.feature}"></a><a class="anchor" href="#top">К перечню признаков</a></article>')
        content.append('</section>')
    (DEST/"index.html").write_text('\n'.join(content)+ '</body></html>',encoding="utf8")


def make_sheets(stage,cols):
    directory=DEST/"review";directory.mkdir(exist_ok=True)
    for start in range(0,len(cols),4):
        group=cols[start:start+4]
        canvas=Image.new("RGB",(1200,690),"white")
        for i,c in enumerate(group):
            with Image.open(DEST/"figures"/f"{stage}__{c}.png") as img:
                img.thumbnail((600,345));canvas.paste(img,(600*(i%2),345*(i//2)))
        canvas.save(directory/f"{stage}_{start//4+1:02d}.jpg",quality=92)


def weekly_rows(stage,d):
    week=pd.to_datetime(d.date).dt.to_period("W-SUN").dt.start_time
    records=[]
    for monday, group in d.groupby(week):
        for col in FEATURES[stage]+OUTPUTS[stage]:
            v=group[col]
            records.append(dict(stage=stage,feature=col,monday=monday.date().isoformat(),
                rows=len(v),days=group.date.nunique(),missing=v.isna().sum(),nonfinite=np.isinf(v).sum(),
                minimum=v.min(),p05=v.quantile(.05),median=v.median(),p95=v.quantile(.95),maximum=v.max()))
    return records


def main():
    DEST.mkdir(parents=True,exist_ok=True);(DEST/"figures").mkdir(exist_ok=True)
    records=[];examples=[];checks={};counts={};weekly=[]
    for stage,(d,models) in datasets().items():
        checks[stage]=check_values(stage,d)
        weekly.extend(weekly_rows(stage,d))
        vals=importance(stage,d,models)
        counts[stage]=dict(rows=len(d),dates=d.date.nunique(),episodes=d.episode_id.nunique())
        print(stage,counts[stage],flush=True)
        cols=FEATURES[stage]+OUTPUTS[stage]
        for col in cols:
            ids=selection(d,stage,col)
            examples.extend(plot_card(stage,col,d,ids))
            v=d[col];name,unit,definition,caution=definitions(stage,col)
            rec=dict(stage=stage,feature=col,name=name,role="input" if col in FEATURES[stage] else "output",
                unit=unit,definition=definition,caution=caution,visual=VISUAL[stage][col],assessment=information_text(stage,col,vals),
                n=len(v),missing=v.isna().sum(),nonfinite=(np.isinf(v)).sum(),unique=v.round(8).nunique(),minimum=v.min(),
                q05=v.quantile(.05),median=v.median(),q95=v.quantile(.95),maximum=v.max())
            for j in (0,1):
                delta,rho,n=vals[(col,j)]
                rec.update({f"delta{j+1}":delta,f"rho{j+1}":rho,f"n_target{j+1}":n})
            records.append(rec)
        make_sheets(stage,cols)
    stats=pd.DataFrame(records)
    pd.DataFrame(weekly).to_csv(DEST/"weekly.csv",index=False)
    stats.to_csv(DEST/"features.csv",index=False);pd.DataFrame(examples).to_csv(DEST/"examples.csv",index=False)
    (DEST/"lineage.json").write_text(json.dumps(dict(window=[START,END],latency_ms=100,rows=counts,
        numeric_rebuild=checks,random_seed=RNG,comparison="min/median/max and seeded random per stage and feature",
        masks="HGB native missing value split; upstream SSL has separate masks",
        model_replay="one_side SSL EV and two saved post-stop heads matched; two retest heads refitted exclusively on April-May and matched saved scores"),indent=2),encoding="utf8")
    render(stats,examples,counts)


if __name__=="__main__":
    with threadpool_limits(2):
        main()
