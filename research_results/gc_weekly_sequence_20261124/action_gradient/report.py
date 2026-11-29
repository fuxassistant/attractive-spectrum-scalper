"""Publish controlled results and the scores of the eight examples read blind earlier."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from train import HERE, RUN


def number(x,places=1,sign=False):
    return format(x,("+" if sign else "")+",."+str(places)+"f").replace(","," ").replace(".",",")


def cases():
    examples = pd.read_csv(RUN/"evaluation/visual/case_outcomes.csv")
    ids = examples.origin_id
    records = []
    for name in ["direct25","direct50","direct75","equal50","ev","widecap50","loss15_50"]:
        pred = pd.read_parquet(HERE/"models"/name/"predictions.parquet").set_index("origin_id").loc[ids]
        budget = 25 if name=="direct25" else (75 if name=="direct75" else 50)
        action = pred["action"+str(budget)].to_numpy()
        net = np.select([action==1,action==-1],[examples.mechanical,examples.opposite],default=0.)
        for i,row in examples.iterrows():
            records.append(dict(case=row.case_id,origin_id=row.origin_id,variant=name,budget=budget,
                                score=pred.score.iloc[i],threshold=pred["threshold"+str(budget)].iloc[i],
                                action=action[i],cash=net[i],mechanical=row.mechanical,opposite=row.opposite))
    out=pd.DataFrame(records)
    out.to_csv(HERE/"examples.csv",index=False)
    return out


def main():
    fixed = pd.read_csv(HERE/"fixed_economics.csv").set_index(["variant","rule"])
    active = pd.read_csv(HERE/"activity.csv").set_index(["variant","rule"])
    release = pd.read_csv(HERE/"released_economics.csv").set_index(["variant","rule"])
    parts = pd.read_csv(HERE/"cash_decomposition.csv")
    common = parts[parts.account.eq("common")].set_index(["variant","rule"])
    policies=[("direct25","q25","Прямая 25%"),("direct50","q50","Прямая 50%"),
              ("direct75","q75","Прямая 75%"),("direct_free","free","Прямая свободная"),
              ("equal50","q50","Равные веса 50%"),("ev","q25","Регрессия 25%"),
              ("ev","q50","Регрессия 50%"),("ev","q75","Регрессия 75%"),("ev","free","Регрессия свободная"),
              ("widecap50","q50","Масштаб 12, 50%"),("loss15_50","q50","Убыток ×1,5, 50%"),
              ("direct50_seed2","q50","Прямая 50%, посев 2"),("ev_seed2","q50","Регрессия 50%, посев 2")]
    text=["# Научилась ли сеть улучшать механическую стратегию?",
        "",
        "На каждом подтверждённом исходном сигнале сеть одновременно оценивает три действия. У каждого известного входа видны обе возможные выплаты при одном и том же будущем закрытии, а пропуск даёт ноль. Направление, ход торгов и цены после публикации скрыты от входа сети. Кандидат появляется на втором или третьем кирпиче Re200/Re500. Исходные 44 200 предложений оцениваются за 44 будущие календарные недели после начального октября. У общего счёта 21 391 место, из них 20 974 имеют наблюдаемые цены обеих сторон.",
        "",
        "## Что приходит на вход и как обучается действие",
        "",
        "LSTM читает 24 завершённых пакета. В каждом есть время формирования, величина реального движения, контракты на доллар, ранний и поздний агрессивный поток. Медианная фактическая длина такой истории — около 19 минут. У снимка 65 признаков механики, текущего и прошлого дня, торговых сессий, расстояний до VWAP и ценовых ориентиров. Ещё одно число — ранее обученный прогноз слома. Есть индикаторы пропущенных полей. В сети 6 242 параметра. 23 торговых даты октября доступны к первому ноябрьскому прогнозу, далее веса обновлялись раз в неделю.",
        "",
        "Регрессия учится двум значениям ограниченной полезности. Прямой градиент сразу меняет вероятности следовать, инвертировать и ждать. Полезность одного действия равна tanh(чистая сумма / 4). При одинаковых весах простое вычитание выплаты механической стратегии меняет отображаемое улучшение, а производная по вероятностям остаётся прежней. Для явной защиты исходных победителей их вклад умножен на 1,5. Это повышает и штраф за упущенный плюс, и поощрение за его улучшение. Контроллер получает дополнительный градиент за отличие ожидаемой активности от заданной. На новых неделях его порог вычислен по четырём предшествующим неделям фактически выданных оценок.",
        "",
        "## Исполнимый результат",
        "",
        "В колонке «заданная» указана цель в обучении и исторической калибровке. На новых неделях фактическая доля меняется с распределением признаков и очередью капитала. Сначала фиксируем одни и те же места для всех. Во втором счёте каждый пропуск немедленно освобождает место следующему опубликованному сигналу. Итог — сумма USD/oz с фактическим спредом и без дополнительной комиссии.",
        "",
        "| Модель и заданная активность | Фактическая на общих местах | Известных сделок | Сумма на общих местах | К случайному с той же активностью и сторонами | На свободном счёте |",
        "|---|---:|---:|---:|---:|---:|"]
    for name,rule,label in policies:
        k=(name,rule)
        text.append(f"| {label} | {number(100*active.loc[k,'activity'])}% | {number(fixed.loc[k,'known_traded'],0)} | {number(fixed.loc[k,'net'],1,True)} | {number(fixed.loc[k,'delta_random'],1,True)} | {number(release.loc[k,'net'],1,True)} |")
    k=("direct50","q50"); x=common.loc[k];y=fixed.loc[k]
    text.extend(["","## Сохранённые проигрыши и упущенные победители","",
        f"Для центральной политики механический итог составил {number(x.follow_on_same_slots)}. Изменения на исходных проигрышах принесли {number(x.on_original_losers,1,True)}, на исходных выигрышах {number(x.on_original_winners,1,True)}, на исходных нулевых исходах {number(x.on_original_flats,1,True)}. В результате осталось {number(x.net,1,True)}. Только пропусками удалось избежать {number(x.avoided_loss_by_wait)} потерь и упустить {number(x.missed_profit_by_wait)} положительной выручки. Полное разложение отдельно учитывает инверсии. Прогресс относительно убыточного механического исхода может сочетаться с отрицательным балансом.",
        "",
        f"Ограниченная полезность меняет экономический смысл. На общей очереди исходная механика дала {number(x.utility_tanh4_follow)} в учебных единицах, постоянная инверсия {number(x.utility_tanh4_invert,1,True)}, центральная сеть {number(x.utility_tanh4,1,True)}, пропуск всех сигналов — 0. В деньгах постоянная инверсия на тех же местах дала −14 442,4 USD/oz. У центральной модели исходы с абсолютной суммой до четырёх долларов дали {number(x.cash_when_abs_at_most4,1,True)}, более крупные — {number(x.cash_when_abs_above4,1,True)}. Для каждой политики опубликованы доля принятия, сумма в деньгах и обе части обучающей цели.",
        "",
        "[Протокол](PROTOCOL_RU.md) · [Активность и направления](activity.csv) · [Общий счёт](fixed_economics.csv) · [Свободный счёт](released_economics.csv) · [Разложение сумм](cash_decomposition.csv) · [Каждая неделя](released_weeks.csv)",""])
    ex=cases()
    text.extend(["## Восемь прежних визуальных эпизодов","",
        "Подбор эпизодов и первичная оценка графиков сделаны до этого опыта. Ниже решение центральной сети. Для пропуска отображается нулевой денежный результат даже когда альтернативный исход скрыт разрывом данных.",
        "","| До решения | Действие | Результат модели | Исходный FOLLOW | После раскрытия |","|---|---|---:|---:|---|"])
    for row in ex[ex.variant.eq("direct50")].itertuples():
        action={1:"следование",0:"пропуск",-1:"инверсия"}[row.action]
        actual=number(row.cash,1,True) if pd.notna(row.cash) else "неизвестен"
        original=number(row.mechanical,1,True) if pd.notna(row.mechanical) else "неизвестен"
        text.append(f"| [{row.case}](../evaluation/visual/prefix/{row.case}.png) | {action} | {actual} | {original} | [Рыночный путь](../evaluation/visual/outcome/{row.case}.png) |")
    text.extend(["","[Все семь политик на восьми эпизодах](examples.csv) · [График активности и баланса](activity_cash.png)"])
    (HERE/"REPORT_RU.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.2))
    fig.subplots_adjust(left=.09,top=.73,bottom=.19,right=.97,wspace=.3)
    fig.text(.035,.91,"Что сеть выиграла, меняя механическую стратегию",weight="bold",size=17,color="#172633")
    fig.text(.035,.82,"GC · 44 недельных проверки · разная цена пропуска исходной прибыли",size=10,color="#485965")
    targets=np.array([25,50,75])
    for label,keys,color in [("Прямой градиент",[(f"direct{t}",f"q{t}") for t in targets],"#168173"),
                             ("Регрессия",[(f"ev",f"q{t}") for t in targets],"#967045")]:
        xs=[100*active.loc[k,"activity"] for k in keys]
        ax.plot(targets,xs,"o-",color=color,label=label)
        bx.plot(xs,[fixed.loc[k,"net"] for k in keys],"o-",color=color,label=label)
    ax.plot(targets,targets,ls=":",color="#747e83",label="Целевая доля")
    ax.set(xlabel="Заданная активность, %",ylabel="Фактическая активность, %",xticks=targets)
    ax.legend(frameon=False,fontsize=8)
    bx.axhline(0,color="#737d84",lw=1)
    bx.set(xlabel="Фактическая активность, %",ylabel="Сумма на общей очереди, USD/oz")
    for axis in (ax,bx):axis.spines[["top","right"]].set_visible(False)
    fig.savefig(HERE/"activity_cash.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":main()
