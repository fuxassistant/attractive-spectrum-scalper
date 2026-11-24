"""Readable side-by-side before/after case index and original weekly model probabilities."""
from pathlib import Path
import json
import pandas as pd
from ledger import HERE, RUN


def main():
    out=HERE/"visual"
    cases=pd.read_csv(out/"case_outcomes.csv")
    blind=json.loads((out/"blind_review.json").read_text(encoding="utf-8"))["cases"]
    reveal=json.loads((out/"outcome_review.json").read_text(encoding="utf-8"))["cases"]
    observed=cases.set_index("case_id")
    records=[]
    details=[]
    for family,variants in [("mamba",["mamba_core","mamba_no_break"]),("lstm",["base","no_break_feature"])]:
        path=RUN/family/"predictions.parquet"
        if not path.exists(): continue
        model=pd.read_parquet(path)
        for variant in variants:
            p=model[model.variant.eq(variant)].set_index("origin_id")
            if len(set(cases.origin_id)-set(p.index)):continue
            pred=p.loc[cases.origin_id].copy()
            pred["case_id"]=cases.case_id.to_numpy()
            for ix,r in pred.iterrows():
                row=observed.loc[r.case_id]
                action="по стороне" if r.p_follow>=.5 else "против"
                net=row.mechanical if r.p_follow>=.5 else row.opposite
                details.append(dict(case_id=r.case_id,origin_id=ix,architecture=family,variant=variant,p_break=r.p_break,
                      p_reach=r.p_reach,p_follow=r.p_follow,open_side=action,realized=net,
                      expected_follow=r.get("ev_follow"),expected_invert=r.get("ev_invert")))
    text=[
      "# Восемь ситуаций из недельной проверки",
      "",
      "Каждый эпизод начинается на опубликованном механическом сигнале. В левой ссылке видны физическая цена, последние завершённые Renko-пакеты и реальная последовательность минут на входе сети. Серая область означает отсутствующие минуты. Нижние столбцы показывают изменение в сторону механики, цвет отражает знак направленного агрессивного потока. Линия показывает логарифм контрактов на доллар абсолютного продвижения. В правой ссылке раскрыты первое касание ±4, исполнимые пути обеих сторон, момент исходного закрытия и видимая часть будущего после него.",
      "",
      "| Эпизод | Механика и дата | До решения | Раскрытие | Механика / инверсия, USD/oz |",
      "|---|---|---|---|---:|"
    ]
    for row in cases.itertuples():
        dollar=lambda x:"неизвестно" if pd.isna(x) else f"{x:+.2f}"
        text.append(f"| {row.case_id} | {row.base}, {row.date} | [До сигнала](prefix/{row.case_id}.png) | [Пути обеих сторон](outcome/{row.case_id}.png) | {dollar(row.mechanical)} / {dollar(row.opposite)} |")
    for before,after in zip(blind,reveal):
        c=before["case_id"]; assert c==after["case_id"]
        text.extend(["",f"## {c}", "",f"Слепое решение {before['action']}. {before['observations'][0]} {before['inference']}",
                     "",after["observed_outcome"]+" "+after["blind_judgment_audit"]])
    if details:
        table=pd.DataFrame(details)
        table.to_csv(out/"case_forecasts.csv",index=False)
        text.extend(["","## Что выдала модель в тот момент","","Суммы получены при выборе только стороны по границе 0,5. Состояние дорогого исполнения, будущий путь и истинная ветвь не подавались на вход.","",
                     "| Эпизод | Архитектура | P слома | P первого касания по механике при достижении | Выбор и исполнимый итог |",
                     "|---|---|---:|---:|---|"])
        for r in table[table.variant.isin(["mamba_core","base"])].sort_values(["case_id","architecture"]).itertuples():
            cash="неизвестно" if pd.isna(r.realized) else f"{r.realized:+.2f}"
            text.append(f"| {r.case_id} | {r.architecture} | {r.p_break:.3f} | {r.p_follow:.3f} | {r.open_side}, {cash} |")
        text.append("")
        text.append("[Все реальные прогнозы с внешним риском и без него](case_forecasts.csv)")
    text.extend(["","До просмотра будущего запечатаны 8 решений, после раскрытия проверены пути и касания. Эти случаи специально выбраны для поиска смысловых ошибок, частоты в архиве вычисляются по всей очереди. [Слепые решения](blind_review.json) · [Проверка после раскрытия](outcome_review.json) · [Денежные цены и часы](case_outcomes.csv)"])
    (out/"REPORT_RU.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    print("Visual report:",len(cases),"cases and",len(details),"model records")


if __name__=="__main__":main()
