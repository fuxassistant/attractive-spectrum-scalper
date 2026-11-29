"""Compact matched principal-neural verdict with the complete horizon grid."""
from pathlib import Path
import pandas as pd
from ledger import HERE


def fmt(value,places=3):
    return f"{value:,.{places}f}".replace(","," ").replace(".",",")


def main():
    data=[];money=[]
    for fam,name in [("Mamba-2","mamba"),("LSTM","lstm")]:
        file=HERE/(name+"_horizons.csv")
        if not file.exists():continue
        a=pd.read_csv(file);a["family"]=fam;data.append(a)
        file=HERE/(name+"_primary_economics.csv")
        if file.exists():
            b=pd.read_csv(file);b=b[b.account.eq("common")].copy()
            b["family"]=fam;money.append(b)
    if not data:return
    metric=pd.concat(data,ignore_index=True)
    txt=["# Что выучили основные модели на каждом сроке","",
         "Октябрь 2025 года отведён первому обучению. Затем идёт 44 календарных недельных шага вплоть до 1 сентября 2026 года. Достижение допускает абсолютное движение mid на четыре доллара в любую сторону в пределах срока. Направление считается среди действительно состоявшихся первых касаний. Исход отсутствующих данных остаётся неизвестным.","",
         "| Очередь и задача | Срок | Известны из слотов | Mamba‑2 AUC | LSTM AUC |",
         "|---|---:|---:|---:|---:|"]
    for account,label in [("common","Один общий счёт"),("all_fixed","Четыре фиксированных потока")]:
        for target,descr in [("reach","достижение"),("direction","сторона")]:
            for h in [5,15,30]:
                q=metric[(metric.account==account)&(metric.target==target)&(metric.horizon==h)].set_index("family")
                if q.empty:continue
                assert q.known.nunique()==1 and q.slots.nunique()==1
                vals=[fmt(q.loc[k,"auc"]) if k in q.index else "—" for k in ["Mamba-2","LSTM"]]
                txt.append(f"| {label}, {descr} | {h} мин | {fmt(q.known.iat[0],0)} / {fmt(q.slots.iat[0],0)} | {vals[0]} | {vals[1]} |")
    txt.extend(["","## Что это дало на счёте","","Правило 0,5 торгует каждый механический сигнал. Оно следует механической стороне при вероятности ≥0,5 и инвертирует её в остальных случаях. При пороге 0,55 модель пропускает среднюю зону. Отдельное денежное правило берёт лучшую из двух положительных оценок суммы или ждёт. Стоимость нативного спреда уже находится в исполнимых сторонах.","",
                "| Сеть | Решение | Известны / неизвестны принятые | Сумма, USD/oz | Прибавка к случайному контролю с теми же действиями |",
                "|---|---|---:|---:|---:|"])
    if money:
        for row in pd.concat(money).itertuples():
            if row.variant not in ["mamba_core","base"]:continue
            names={"side50":"Сторона при 0,5","confidence55":"Уверенность 0,55","cash_head":"Денежное ожидание",
                   "cash_head_spread_quarter":"Денежное ожидание и спред ≤¼ Re"}
            if row.rule not in names:continue
            txt.append(f"| {row.family} | {names[row.rule]} | {fmt(row.known_traded,0)} / {fmt(row.unknown_traded,0)} | {fmt(row.net,1)} | {fmt(row.delta_random,1)} |")
    txt.extend(["","[Полный денежный аудит](REPORT_RU.md) · [Примеры входов и путей](visual/REPORT_RU.md)"])
    (HERE/"PRIMARY_RU.md").write_text("\n".join(txt)+"\n",encoding="utf-8")


if __name__=="__main__":main()
