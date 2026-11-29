"""Assemble two offline, cross-linked Russian atlases and their searchable inventory."""
from html import escape
from pathlib import Path

import pandas as pd

OUT=Path("research_results/poi_atlas")
STYLE="""
:root{color-scheme:light;--ink:#193335;--mut:#4a6567;--rule:#c1cfca;--paper:#f7f7f1;--accent:#006964}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:17px/1.55 Inter,'Segoe UI',sans-serif}
main,nav{max-width:1100px;margin:auto;padding:0 clamp(16px,4vw,48px)}nav{display:flex;gap:1.1rem;flex-wrap:wrap;padding-top:18px;padding-bottom:18px;border-bottom:1px solid var(--rule)}
a{color:var(--accent);text-underline-offset:.16em}nav a{font-size:.9rem}a:hover{color:#713c28}
main{padding-top:22px;padding-bottom:60px}h1,h2,h3{line-height:1.17;text-wrap:balance}
h1{font:normal clamp(2.3rem,5vw,4rem)/1.05 Georgia,serif;max-width:900px;margin:12px 0 22px}
h2{font:normal clamp(1.55rem,3vw,2.25rem)/1.15 Georgia,serif;margin:36px 0 12px}
h3{margin:9px 0}p{margin:9px 0 15px}section{scroll-margin-top:10px}.lead{max-width:820px;font-size:1.12rem}
.twocol{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.box{background:#fff;border:1px solid var(--rule);border-radius:5px;padding:15px 18px}
.box p{font-size:.96rem}.rule{border-top:1px solid var(--rule);margin-top:22px;padding-top:2px}
.buttons{display:flex;gap:7px;flex-wrap:wrap;margin:8px 0}.buttons a,button,input{font:inherit;color:var(--ink);border:1px solid var(--rule);background:#fff;border-radius:4px;padding:7px 11px}
button{cursor:pointer}button[aria-pressed=true]{background:var(--ink);color:white}input{width:100%;margin:.5rem 0}
figure{margin:16px 0}figure img{display:block;width:100%;max-height:610px;object-fit:contain;background:white}figcaption,.sub,small{color:var(--mut);font-size:.9rem}
.list{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));column-gap:23px}.row{padding:8px 0;border-bottom:1px solid var(--rule);min-width:0}
.row a{display:block}.row small,.row code{overflow-wrap:anywhere}.row code{font-size:.84rem}.row[hidden]{display:none}
.table{overflow-x:auto}table{width:100%;border-collapse:collapse;background:white}td,th{padding:8px 10px;border-bottom:1px solid var(--rule);text-align:left;font-variant-numeric:tabular-nums}th{font-size:.9rem}
@media(max-width:690px){.twocol,.list{grid-template-columns:1fr}body{font-size:16px}nav{gap:.8rem}main{padding-top:15px}td,th{padding:6px}}
"""
NAV='<nav><a href="features.html">Атлас признаков</a><a href="learning.html">Атлас обучения</a><a href="calendar/index.html">Данные и недели</a></nav>'


def write(name,title,content):
    (OUT/name).write_text(f'<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title><style>{STYLE}</style></head><body>{NAV}<main><h1>{title}</h1>{content}</main></body></html>',encoding="utf8")


def box(title,href,body):
    return f'<section class="box"><h3><a href="{href}">{title}</a></h3><p>{body}</p></section>'


def feature_page():
    base=pd.read_csv(OUT/"base/definitions.csv")
    policy=pd.read_csv(OUT/"policy/features.csv")
    info="""<p class="lead">GC, 6 июля — 30 августа 2026. На каждой карточке — определение, единица измерения, момент доступности, минимум, медианный пример, максимум и случайный эпизод. Признак можно искать по названию трейдера или по имени столбца в коде.</p>"""
    info+='<div class="twocol">'+box("Уровни, VWAP и Renko","base/index.html","15 последовательных каналов, 27 полей контекста и ещё одно поле геометрического контроля. Маски отсутствия приведены отдельно.")+box("Постановка заявки, стоп и повторный тест","policy/index.html","52 входа по этапам принятия решения и 8 промежуточных оценок. Здесь можно сопоставить расстояние до лимита, вероятность его исполнения и результат после исполнения.")+'</div>'
    info+="""<h2>Что видно в исходных данных</h2>
<p>Сырые архивы покрывают 39 из 40 будних дат восьми календарных недель. 31 июля отсутствует. 29 июля наблюдаемый контракт меняется с GCQ6 на GCZ6. В этом окне 674 решения и 20 220 пакетов по 30 секунд. Каждая последовательность занимает 15 минут.</p>
<p>У 34 из 674 решений последней котировке больше секунды, максимальный возраст 4,338 с. Секундная сетка может повторять последнюю доступную котировку. Взвешенные торговым объёмом VWAP и их разброс отдельно сверены с лентой исполнений. <a href="calendar/index.html">Проверка источников и недель</a>.</p>
<p>Знаку требуется точка отсчёта. В базовом контексте +1 у Renko означает согласие с направлением исходной сделки. Для нового лимита движение и отрыв от VWAP пересчитываются в направлении предполагаемого ордера. Отдельный повторный тест использует минуты UTC, а модель первоначальной заявки — минуты от открытия Лондона.</p>
<h2>Как читать информативность</h2><p>Базовые карточки показывают изменение ошибки Brier у отдельного поля на названных целях. В карточках решения приведены перестановки признака и его связь с каждой целевой переменной. Сравнивать числа следует в пределах одной метрики, цели и выборки.</p>
<p>Для прогноза сжатия контроль только с шириной последней минуты дал Brier 0,1553. При добавлении необработанного пятиминутного объёмно-взвешенного разброса ошибка снизилась до 0,1490, а у разброса, делённого на текущую ширину, — до 0,1445. Для посещения фиксированного уровня +1 USD/oz лучше проявился абсолютный путь: 0,2156 против 0,2237 у нормированного. Значимость канала меняется вместе с единицей, в которой задана цель. <a href="base/scale_ablation.csv">Смена масштаба и парные интервалы</a>.</p>"""
    info+='<section id="catalog"><h2>Указатель признаков</h2><label for="query">Найти поле</label><input id="query" type="search" placeholder="Например, VWAP, время, spread, риск"><div class="buttons" id="filters">'
    types={"all":"Все","base":"Базовые входы","mask":"Маски","entry":"Заявка","stop":"После стопа","retest":"Повторный тест","output":"Оценки моделей"}
    for tag,caption in types.items():
        info+=f'<button data-kind="{tag}" aria-pressed="{str(tag=="all").lower()}">{caption}</button>'
    info+='</div><p id="count" aria-live="polite" class="sub"></p><div class="list">'
    def row(kind,name,key,href,tag,extra):
        return f'<div class="row" data-kind="{kind}" data-stage="{tag}" data-search="{escape(extra,quote=True)}"><a href="{escape(href,quote=True)}">{escape(name)}</a><code>{escape(key)}</code> <small>· {types[kind]}</small></div>'
    for r in base.itertuples():
        info+=row("mask" if r.is_mask else "base",r.title+(" · нет данных" if r.is_mask else ""),r.id,"base/"+r.card,"",r.model)
    for r in policy.itertuples():
        kind=r.stage if r.role=="input" else "output"
        info+=row(kind,r.name,r.feature,f"policy/index.html#{r.stage}-{r.feature}",r.stage,r.unit)
    info+='''</div></section><script>
const query=document.querySelector('#query'), rows=[...document.querySelectorAll('.row')], toggles=[...document.querySelectorAll('#filters button')]; let selected='all';
function filter(){const term=query.value.trim().toLowerCase(); let found=0; for(const el of rows){const text=(el.textContent+' '+el.dataset.search).toLowerCase();el.hidden=!(text.includes(term)&&(selected==='all'||selected===el.dataset.kind||selected===el.dataset.stage));if(!el.hidden)found++}document.getElementById('count').textContent='Карточек в выборке: '+found;}
query.addEventListener('input',filter);for(const b of toggles)b.addEventListener('click',()=>{selected=b.dataset.kind;for(const other of toggles)other.setAttribute('aria-pressed',String(other===b));filter()});filter();
</script>'''
    write("features.html","Как игрок видит рынок",info)


def learning_page():
    info="""<p class="lead">Какие ошибки толкают веса сети и оценки деревьев, когда цена подходит к границе или выходит за неё? В атласе можно проследить путь от конкретного ценового эпизода до функции потерь, производной и шага обучения.</p>"""
    info+='<div class="twocol">'+box("Нейросеть GRU по эпохам","gradient/index.html","Две инициализации, предобучение, перенос, обучение с нуля и замороженный кодировщик. Реальные градиенты параметров, шаги AdamW, чувствительность входов и семь прогнозируемых величин.")+box("Деревья по итерациям","trees/index.html","Шесть задач. Для каждой показаны остаток, очередная поправка и ошибка на обучении и восьми неделях. Примеры привязаны к цене и фактическому исходу.")+'</div>'
    info+="""<h2>Учится ли модель тому, что нужно трейдеру?</h2><p>При предобучении GRU награда за сделку не участвует. Сеть получает ошибку за распределения конечной цены и посещённых уровней. Дообучение добавляет локальное расширение, крупный ход, сжатие и обход двух стенок. Во время проверки вычислена также чувствительность ошибки к отдельным каналам. Это другой показатель, чем градиент параметров, использованный оптимизатором.</p>
<p>На восьми неделях у перенесённой GRU средневзвешенная ошибка проверки составила 1,580 после первой эпохи, 1,521 после шестой и 1,528 после восьмой. У сети с нуля после восьмой — 1,522. Выбирать эпоху по этим контрольным датам задним числом означало бы подгонять оценку.</p>
<p>В последней эпохе на 40 реальных обучающих мини-пакетах двух инициализаций средняя норма взвешенного градиента общего кодировщика от задачи сжатия равна 0,0391, от задачи обхода обеих стенок — 0,0099. В 39 из 40 пакетов градиенты достижения верхних и нижних уровней имели отрицательное скалярное произведение. Это конкуренция обновлений общей сети. Для трейдера нижняя и верхняя стенки всё равно могут быть посещены в одном коридоре.</p>
<figure><a href="gradient/trajectory.png"><img src="gradient/trajectory.png" alt="Изменение градиентов и обучения GRU по эпохам"></a><figcaption>Путь оптимизации GRU. Полные значения, веса задач, объём выборки и сравнение с архивными весами доступны в нейросетевом разделе.</figcaption></figure>
<h2>Исполнение и результат сделки</h2><p>У деревьев прогноз исполнения заявки переносится на поздние даты. Прогноз прибыли после исполнения, а также оценка ценности повтора и разворота на этой проверке остались слабее своих постоянных исходных прогнозов по функции потерь. Уменьшение ошибки на обучающих примерах к этому выводу не ведёт само по себе.</p><div class="table"><table><thead><tr><th>Что предсказывали</th><th>Строк</th><th>До деревьев</th><th>После деревьев</th></tr></thead><tbody>"""
    texts=["Добавка от повтора, ½ MSE","Добавка от разворота, ½ MSE","Есть прибыльная сторона, log loss","Сторона в случаях с одним победителем, log loss","Исполнение лимита, log loss","Плюс после исполнения, log loss"]
    for name,r in zip(texts,pd.read_csv(OUT/"trees/summary.csv").itertuples()):
        info+=f'<tr><td>{name}</td><td>{r.audit_n}</td><td>{r.before:.4f}</td><td>{r.after:.4f}</td></tr>'
    info+="""</tbody></table></div>
<h2>Почему отдельная сделка даёт большой градиент</h2>
<p>8 июля в 12:46:24 UTC модель оценила повторный лонг в −0,45R. После покупки по 4086,80 bid пересёк цель 4088,20. За задержку до исполнения в 102,81 мс доступный bid поднялся до 4091,20. Итог нового лота +4,40 USD/oz, или +6,29R. Такой пример просит дерево поднять оценку повтора на +6,73R до усреднения по листу. По пути от входа до выхода зарегистрированы 94 сделки объёмом 219 контрактов. На четырёх наибольших остатках повтора в этом окне сосредоточено около 15% суммы квадратов ошибок.</p>
<p>В слепом разборе по котировкам до решения этот лонг был пропущен. 13 июля направление последующего движения вниз было прочитано верно, но проданный лот вышел по стопу раньше падения. На этом примере градиент штрафует реально исполненную попытку. <a href="trees/jump.json">Сверка исходного скачка</a> · <a href="trees/tails.csv">Доля крайних ошибок</a>.</p>
<div class="table"><table><thead><tr><th>Эпизод, UTC</th><th>До решения</th><th>После раскрытия</th></tr></thead><tbody>"""
    for i,txt in enumerate(["8 июля · 12:46:24","13 июля · 16:26:18","20 августа · 19:15:23","25 августа · 17:12:34"],1):
        info+=f'<tr><td>{txt}</td><td><a href="review/prefix/a{i}.png">Посмотреть префикс</a></td><td><a href="review/outcome/a{i}.png">Путь и исполнение</a></td></tr>'
    info+='</tbody></table></div><p><a href="review/outcome_review.json">Решения и сверка после раскрытия</a> · <a href="trees/weeks.csv">Поправки деревьев по неделям</a></p>'
    write("learning.html","Градиент обучения глазами трейдера",info)


def main():
    feature_page();learning_page()
    body='<p class="lead">Восемь календарных недель торгов фьючерсом на золото, с 6 июля по 30 августа 2026. В двух атласах можно пройти от рыночного эпизода к числам на входе модели и к ошибке, которая меняла её оценку.</p>'
    body+='<div class="twocol">'+box("Атлас признаков","features.html","Поиск по каждому входу, его физический смысл, медианные, крайние и случайные примеры.")+box("Атлас градиента","learning.html","Динамика по эпохам и деревьям, локальные ошибки и проверка на рыночной траектории.")+'</div>'
    body+='<section class="rule"><h2>Проверка источников и перенос</h2><p>У исходного игрока 39 записанных дат и 674 уникальных решения у POI. В нативном архиве также нашлись все 40 будней с 1 июня по 24 июля и 13 доступных дат сентября после 1-го числа. На этих двух дополнительных периодах проверена одна и та же замороженная тактика с отдельным правилом выбора зон каждые 15 минут. Исполнение учитывает нативные bid/ask, нулевая дополнительная комиссия применяется на обеих сторонах. <a href="calendar/index.html">Календарь, пропуски, сверка ленты и результаты по неделям</a>.</p></section>'
    body+='<p class="sub">Для просмотра без интернета откройте index.html из распакованной папки. <a href="qa/verification.json">Сверка карточек, графиков и ссылок</a> · <a href="qa/tests_poi.log">260 профильных тестов</a> · <a href="qa/tests_all.log">Полный прогон, включая 20 известных падений</a>.</p>'
    write("index.html","Аудит игрока на золоте",body)


if __name__=="__main__":
    main()
