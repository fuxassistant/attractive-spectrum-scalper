"""Build a standalone Russian handoff from the frozen research ledgers."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from .profit_sequence_data import DEST,ORDERS,save_json


def describe(role,freeze):
    spec=freeze["roles"][role]
    if "constant" in spec:
        return ORDERS[spec["constant"]]
    models={r["candidate"]:r for r in freeze["models"]}
    one=models[spec["models"][0]]
    cfg=one["cfg"]
    arch={"summary":"MLP по сводкам","cnn":"CNN","gru":"GRU","transformer":"Transformer"}[cfg["arch"]]
    target={"binary":"два выхода","hurdle":"раздельные знак и размер","direct":"прямой прирост"}[one["kind"]]
    stream={"joint":"котировки и MBO","price":"котировки","flow":"MBO"}[cfg["mode"]]
    clock={"uniform90":"30 точек за 90 с","activity90":"30 точек по активности за 90 с"}.get(cfg.get("clock"),f"{cfg['seconds']} с")
    control="по чистому приросту" if spec["rule"]=="net" else "со штрафом за риск"
    reach=", проверка достижимости" if spec.get("mechanical_feasibility") else ""
    return f"{arch}, {target}, {stream}, {clock}, повторов {len(spec['models'])}, {control}{reach}"


def num(v,digits=2,signed=False):
    if not np.isfinite(v):return "—"
    return (f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}").replace(".",",")


def table(head,rows):
    return ["| "+" | ".join(head)+" |","| "+" | ".join(["---"]*len(head))+" |"]+["| "+" | ".join(str(x) for x in row)+" |" for row in rows]


def run(root,out,selection=None,ablations=None):
    f=json.loads((out/"freeze.json").read_text())
    n=json.loads((out/"native_receipt.json").read_text())
    g=pd.read_csv(out/"gate_results.csv")
    p=pd.read_csv(out/"portfolio_results.csv")
    ledger=pd.read_parquet(out/"portfolio.parquet",columns=["date","origin_ns","target_frac","role","arm","net"])
    identities=[]
    for frac,group in ledger.groupby("target_frac"):
        base=group[group.role.eq("hard")].set_index(["date","origin_ns"])
        for role,candidate in group.groupby("role"):
            by_slot=candidate.set_index(["date","origin_ns"])
            if not base.index.equals(by_slot.index):
                raise ValueError("Cannot align final portfolio schedule")
            unknown=base.net.isna()|by_slot.net.isna()
            equal=base.arm.eq(by_slot.arm)
            identities.append(dict(fraction=frac,role=role,unknown_absolute=int(unknown.sum()),
                increment_known_equal_action=int((unknown&equal).sum()),unidentified_increment=int((unknown&~equal).sum()),
                observed_delta=round(float((by_slot.net-base.net).sum()),8)))
    unknown_info=pd.DataFrame(identities)
    unknown_info.to_csv(out/"portfolio_unknown_identity.csv",index=False)
    c=pd.read_csv(out/"paired_session_intervals.csv")
    z=pd.read_csv((ablations or root/"development_ablation_pairs")/"pooled_deep.csv")
    s=json.loads(((selection or root/"selection")/"model_selection.json").read_text())
    possible={role:describe(role,f) for role in f["roles"]}
    names={"hard":"Исходный hard","tight":"Всегда tight","fixed_train":"Один выход на всю выборку","selected":"Выбор по всем gate",
        "adaptive":"Лучший адаптивный","deep":"Лучший по порядку кадров","summary":"Лучший MLP по сводкам",
        "binary":"Выбор HARD/TIGHT","portfolio":"Выбор по счёту","expert_base":"Семь исходных вариантов","expert":"С учётом достижимости",
        "replicated":"Лучший по трём и более сидам"}
    roles=[r for r in ["hard","tight","fixed_train","selected","replicated","binary","portfolio","expert"] if r in possible]
    dates=f["evaluation_dates"]
    screening=("Февральская репетиция процедуры." if f["screening"]=="rehearsal" else
        "Веса и решения сохранены до чтения мартовских и апрельских исходов этой ветки. В проекте часть тех же дат ранее участвовала в исследованиях.")
    text=["# История ленты после первых +0,25R","",
        f"На {len(dates)} исторических сессиях с {dates[0]} по {dates[-1]} зафиксировали {f['gate_rows']} решений о выходе из уже открытой позиции GC. {screening}",
        "","Прибыль на границе решения измерена по исполнимой стороне bid/ask после сбора 0,30 USD/oz. Все политики имели одинаковый вход, исходную защиту, одну цель и максимум 540 секунд после исполнения. Tight требует +0,50R для первого запроса и ставит защиту в 0,35R за исполнимой котировкой. Изменение приходит через 100 мс.",
        "","## Один счёт с фиксированным расписанием","",
        "В этом расчёте задача входа задана заранее. Через 12 минут после предыдущего предложения сравниваются расстояния до двух границ шестиминутного диапазона. Выбирается ближняя граница. На каждое предложение приходится максимум одна позиция. Основная дистанция цели составляет 0,50 ширины. В таблице суммируются известные сопоставимые результаты на одну унцию. Интервал относится к средней разнице за торговую сессию.",""]
    pt=p[p.frac.eq(.5)].set_index("role")
    rr=[]
    for role in roles:
        v=pt.loc[role]
        rr.append([names[role],int(v.slots),int(v.fills),int(v.gates),int(v.active_orders),int(v.unknown_pairs),
            num(v.selected_known_net),num(v.total_delta,signed=True),
            f"{num(v.mean_daily_delta,signed=True)} [{num(v.ci025,signed=True)}, {num(v.ci975,signed=True)}]"])
    text+=table(["Политика","Предложений","Входов","Gate","Выборов иной защиты","Неизвестно пар","Чистый USD/oz","Δ к hard","Δ за сессию, 95%"],rr)
    text+=["","Столбец выбора иной защиты считает назначенные правила. Для фактического переноса стопа рынок должен достичь его порога, а сообщение о переносе — успеть до исполнения выхода."]
    selected_unknown=unknown_info[unknown_info.fraction.eq(.50)&unknown_info.role.eq("selected")].iloc[0]
    text+=["",f"На основной цели у выбранного контроллера {int(selected_unknown.unknown_absolute)} предложений имеют неизвестную абсолютную сумму. В {int(selected_unknown.increment_known_equal_action)} из них обе политики приняли одно и то же решение, поэтому прирост известен и равен нулю. Неразрешённых разностей осталось {int(selected_unknown.unidentified_increment)}."]
    if "selected" in pt.index:
        v=pt.loc["selected"]
        secondary=p[p.frac.eq(.85)&p.role.eq("selected")].iloc[0]
        text+=["",f"Для основной цели средний исход худших 5% сопоставимых исполненных позиций составил {num(v.filled_expected_shortfall5)} USD/oz, при исходном hard — {num(v.hard_filled_expected_shortfall5)}. Максимальная просадка по известным исходам составила {num(v.known_only_max_drawdown)} против {num(v.hard_known_only_max_drawdown)}. При второй заранее заданной цели, 0,85 ширины, прирост составил {num(secondary.total_delta,2,True)} USD/oz за {int(secondary.days)} сессий."]
    text+=["","При пропуске данных абсолютный результат сделки остаётся неизвестным. У одинаковых действий равенство прироста установлено самим определением сравнения. Для таких случаев и разных исходов см. unknown_scenarios.csv. Для цели 0,85 ширины в portfolio_results.csv рассчитан отдельный счёт.","",
        "## Выбор на уже сработавшем gate","",
        "Один рыночный эпизод может одновременно присутствовать в нескольких масштабах и целях. Сумма условных результатов не представляет капитал счёта.",""]
    rr=[]
    for role in [r for r in roles if r!="hard"]:
        row=g[(g.role==role)&(g.comparator=="hard")&(g.cohort=="all")].iloc[0]
        sub=c[c.role.eq(role+"_vs_hard")].set_index("metric")
        v=sub.loc["net"]
        rr.append([names[role],int(row.complete_pairs),num(100*row.nonhard/row.gates,1)+"%",
            f"{num(v.day_equal,3,True)} [{num(v.ci025,3,True)}, {num(v.ci975,3,True)}]",
            num(sub.loc["mae","day_equal"],3,True),num(sub.loc["strict","day_equal"]*100,2,True),num(sub.loc["favorable","day_equal"]*100,2,True)])
    text+=table(["Политика","Пар","Выбор иной защиты","Δ USD/oz за gate, 95%","Δ MAE","Строго, Δ п.п.","Favorable, Δ п.п."],rr)
    if "selected" in possible:
        tight=c[(c.role=="selected_vs_tight")&(c.metric=="net")].iloc[0]
        text+=["",f"При сравнении выбранной модели с заранее заданным tight на той же позиции разница составила {num(tight.day_equal,3,True)} USD/oz за gate, 95% [{num(tight.ci025,3,True)}, {num(tight.ci975,3,True)}]."]
    text+=["","Строгое попадание требует чистого исхода от 0,50R, MAE до 0,75R и отката от достигнутого максимума до 1R. Более мягкое попадание требует положительного чистого исхода, MAE до 1,50R и отката до 2R."]
    comparisons=[]
    for r in ["selected","binary","portfolio"]:
        path=out/"matched_portfolio"/(r+"_0.5_placebo_summary.csv")
        if not path.exists():continue
        tmp=pd.read_csv(path)
        for tag,label in [("origin_vector","Два часа, набор доступных решений"),("protocol_6h","Шесть часов, сторона и цель")]:
            v=tmp[tmp.control.eq(tag)].iloc[0]
            comparisons.append([names[r],label,int(v.n),int(v.movable_slots),num(v.day_equal_delta,3,True),
                f"{num(v.q025,3,True)} … {num(v.q975,3,True)}",num(100*v.above_fraction,1)+"%"])
    if comparisons:
        text+=["","## Контроль с такой же частотой действий","",
            "На основном счёте оставили исходные места входа. Для позиций, достигших gate, переставили защитные решения внутри одинакового календарного контекста. Последний столбец показывает долю перестановок, достигших результата контроллера. Сравниваются известные приросты на gate, поэтому сумма по счету имеет другой знаменатель.",""]
        text+=table(["Политика","Способ перестановки","Gate","Потенциально подвижны","Реальный Δ","Центральные 95% контролей","Достигли результата"],comparisons)
    text+=["","## Состав выбранных контроллеров",""]
    text+=table(["Роль","Реализация"],[[names.get(r,r),possible[r]] for r in f["roles"]])
    text+=["","## Сопоставления на данных до марта",""]
    for name,title in [("shuffle_order","Перемешивание ранних кадров с сохранением последнего"),("price","Только ценовая история и геометрия"),("flow","Только история потока и геометрия")]:
        v=z[(z.kind=="direct")&(z.rule=="net")&(z.population=="dense")&(z.contrast==name)].iloc[0]
        text.append(f"- {title}. Разница полного контроллера против этого варианта составила {num(v.ref_minus_alt_mean,4,True)} USD/oz на gate, 95% [{num(v.ci025,4,True)}, {num(v.ci975,4,True)}]. Действия расходились в {num(100*v.action_disagreement,1)}% случаев.")
    physical=json.loads((root/"development_feasibility"/"receipt.json").read_text())
    labels=pd.read_csv(root/"development_teacher_targets"/"teacher_ambiguity.csv").iloc[0]
    text+=["","## Как формулировать метку оракула","",
        f"При общей позиции и семи возможных выходах в {num(100*labels.exact_tie_fraction,1)}% полных предмартовских случаев лучшую чистую сумму дали сразу несколько действий. На один gate приходилось в среднем {num(labels.mean_distinct_exits,2)} разных времени выхода. Таблица development_teacher_targets/teacher_only.parquet сохраняет все одинаково лучшие доступные варианты и отдельный список с допуском 0,10R.",
        "",f"Если цена должна пересечь исходную цель раньше, чем защиту удастся поставить, действие можно исключить по известным параметрам сделки. До марта так исключено {physical['impossible_plan_rows']} пар позиции и защиты. Чистый результат, худшее отклонение, откат и время выхода совпадали с исходным hard в каждой проверенной паре."]
    frontier=root/"development_pareto_teacher"
    if (frontier/"receipt.json").exists():
        cover=pd.read_csv(frontier/"duration_quality.csv").set_index(["grade","remaining_seconds"])
        fr=json.loads((frontier/"receipt.json").read_text())
        text+=["",f"На {fr['non_unique_frontier']} из {fr['known']} предмартовских полных позиций оставалось несколько разных исходов, между которыми приходилось выбирать. Один мог заплатить больше, другой — закрыться раньше, с меньшим отклонением или откатом. Таблица ниже показывает долю позиций, для которых хотя бы одна из семи доступных стратегий уложилась одновременно в указанные качество и длительность после gate. В расчёте действуют исходные правила выхода. Принудительное закрытие таймером потребовало бы нового исполнения по котировкам.",""]
        text+=table(["Оставшееся время","Строгое качество доступно","Favorable доступно"],
            [[f"{t} с",num(100*cover.loc[("strict",t),"feasible_share_complete"],1)+"%",num(100*cover.loc[("favorable",t),"feasible_share_complete"],1)+"%"] for t in [30,90,180,540]])
    pruning=root/"development_pruning_teacher"
    if (pruning/"training_pruning_effect.csv").exists():
        pr=pd.read_csv(pruning/"training_pruning_effect.csv")
        cnn=pr[pr.arch.eq("cnn")&pr.objective.eq("pair_cash")].iloc[0]
        mlp=pr[pr.arch.eq("summary")&pr.objective.eq("pair_cash")].iloc[0]
        counts=[json.loads((pruning/(a+"_status.json")).read_text())["complete_fits"] for a in ["cnn","summary"]]
        text+=["",f"После фиксации окончательных моделей на более ранних датах проверили, стоит ли убирать недостижимые решения и из примеров для обучения. Модели обеих групп при исполнении могли выбирать только осуществимые действия. Завершено {sum(counts)} из 36 парных повторных обучений. При денежном весе сравнений прибыль на одно решение изменилась у CNN на {num(cnn.mean_pruned_minus_unpruned,4,True)} USD/oz [{num(cnn.ci025,4,True)}, {num(cnn.ci975,4,True)}], у MLP — на {num(mlp.mean_pruned_minus_unpruned,4,True)} [{num(mlp.ci025,4,True)}, {num(mlp.ci975,4,True)}]. Это отдельные исследовательские интервалы. Простая замена метки при том же исполнении устойчивого денежного преимущества не принесла."]
    if "expert" in f["roles"]:
        v=c[(c.role=="expert_vs_expert_base")&(c.metric=="net")].iloc[0]
        text+=["",f"На окончательном периоде повторное ранжирование доступных вариантов теми же весами изменило чистый результат на {num(v.day_equal,4,True)} USD/oz на gate, 95% [{num(v.ci025,4,True)}, {num(v.ci975,4,True)}]."]
    grade=pd.read_csv(out/"grade_support.csv").set_index("grade")
    text+=["",f"В момент решения жёсткий критерий был уже недостижим для {int(grade.loc['strict','already_impossible'])} из {f['gate_rows']} позиций, более мягкий — для {int(grade.loc['favorable','already_impossible'])}. Среди полных пар с достаточным запасом риска хотя бы один выход прошёл строгий критерий в {num(100*grade.loc['strict','grade_available_if_prior_budget'],1)}% случаев, более мягкий — в {num(100*grade.loc['favorable','grade_available_if_prior_budget'],1)}%."]
    skill=out/"forecast_skill_vs_priors.csv"
    if skill.exists():
        sc=pd.read_csv(skill)
        chosen=sc[sc.role.eq("selected")&sc.reference.eq("geometry")]
        if len(chosen):
            rr=[]
            for key,label in [("delta_net_r","Квадратичная ошибка прироста в R"),("tail_loss_025r","Риск ухудшения более чем на 0,25R"),("strict","Строгое попадание"),("favorable","Более мягкое попадание")]:
                r=chosen[chosen.target.eq(key)&chosen.enforce_pregate_ceiling.eq(key in ("strict","favorable"))].iloc[0]
                rr.append([label,num(r.model_loss,4),num(r.baseline_loss,4),f"{num(r.mean_loss_saved,4,True)} [{num(r.ci025,4,True)}, {num(r.ci975,4,True)}]"])
            text+=["","## Ценность прогноза при одном и том же выборе выхода","",
                "Обе модели оценивают точно то действие, которое зафиксировал контроллер. Простой прогноз использует прошлую частоту для данной геометрии сделки, времени от входа и уже пройденного неблагоприятного участка. Для вероятностей попадания обе модели учитывают израсходованный к решению риск. Положительная разница означает меньшую ошибку контроллера.",""]
            text+=table(["Что прогнозировали","Ошибка модели","Ошибка простого прогноза","Выигрыш модели, 95%"],rr)
    funnel=root/"development_range_funnel"/"funnel_all_scales.csv"
    if funnel.is_file():
        ff=pd.read_csv(funnel)
        ff=ff[ff.grain.eq("one_range_origin_and_scale")&ff.period.eq("December-February")]
        base=ff[ff.axis.eq("cycle_band")]
        cycles=base[base.state.isin(["2","3+"])]
        center=ff[ff.axis.eq("center_band")&ff.state.isin(["2..3","4..6","7+"])]
        text+=["","## Сколько в этих данных зрелых диапазонов","",
            f"До марта, на {int(base.proposals.sum())} разных допущенных предложениях времени и масштаба за декабрь–февраль, у {int(cycles.proposals.sum())} встретилось хотя бы два полных возврата от края до края. Для {int(cycles.gate.sum())} из них был достигнут первый прибыльный порог хотя бы по одному направлению и цели. Два и более перехода через центральную полосу наблюдались на {int(center.proposals.sum())} предложениях, из них {int(center.gate.sum())} дошли до порога. Эти два определения повторения описывают разные движения."]
    shape=out/"shape_checks"/"shape_conditioned_timing.csv"
    if shape.is_file():
        zs=pd.read_csv(shape)
        rr=[]
        for b,title in [("contracted","Сужение"),("stable","Стабильная ширина"),("expanded","Расширение")]:
            row=zs[zs.role.eq("adaptive")&zs.axis.eq("range_width_change")&zs.band.eq(b)]
            if row.empty:continue
            v=row.iloc[0]
            rr.append([title,int(v.known),int(v.movable_known),num(v.raw,3,True),num(v.null,3,True),
                       f"{num(v.excess,3,True)} [{num(v.simultaneous_low,3,True)}, {num(v.simultaneous_high,3,True)}]"])
        text+=["","## Зависел ли выбор защиты от сжатия диапазона","",
            "Внутри каждой формы сравнили выбор контроллера с той же частотой защит среди позиций того же дня, двухчасового окна, стороны, масштаба и цели. Для случайной перестановки средний результат вычислен точно по всем доступным выходам. Столбец доступных перестановке учитывает только случаи с несколькими разными назначениями в группе. Интервалы учитывают совместный просмотр трёх признаков формы у двух контроллеров.",""]
        text+=table(["Форма","Сопоставимых ворот","Доступны перестановке","Δ к hard","Ожидаемый Δ перестановки","Прирост к перестановке, 95%"],rr)
    text+=["",f"В основной процедуре сравнивали {s['candidates']} доступных политик на {s['dates']} сессиях декабря, января и февраля. При общей смене знака дневных результатов максимум случайного перебора достигал выбранного результата в {num(100*s['search_null_fraction'],1)}% повторов. При совместной смене знака внутри недели доля составила {num(100*s['weekly_search_null_fraction'],1)}%.",
        "","## Контроль исполнения и воспроизводимости","",
        f"Независимый симулятор пересчитал {n['rows']} записей исходного расписания по нативным котировкам, расхождений {n['failed']}. Не допущенные к выставлению ордера предложения остаются в календарном счёте с нулём.",
        "",f"SHA-256 файла зафиксированных решений — {f['decisions_sha']}. Подробные сопоставления с равной частотой действий находятся в matched и matched_portfolio. Оценки по дням, цене и пройденным колебаниям находятся в portfolio_days.csv, weekly_gate_results.csv и gate_state_strata.csv."]
    (out/"report_ru.md").write_text("\n".join(text)+"\n",encoding="utf8")
    conditional={}
    for r in roles:
        relative={}
        for comp in ["hard","tight"]+(["expert_base"] if r=="expert" else []):
            rows=c[c.role.eq(r+"_vs_"+comp)].set_index("metric")
            if rows.empty:
                continue
            relative[comp]={k:{j:float(rows.loc[k,j]) for j in ["day_equal","ci025","ci975","moving_5_session_ci025","moving_5_session_ci975"]}
                for k in ["net","mae","drawdown","holding","strict","favorable","avoided_loss","sacrificed_gain","adverse_quarter_r"]}
        conditional[r]=relative
    small_controls={}
    for r in [v for v in ("selected","binary","portfolio") if v in f["roles"]]:
        data=pd.read_csv(out/"matched_portfolio"/(r+"_0.5_placebo_summary.csv")).set_index("control")
        small_controls[r]={tag:{k:float(data.loc[tag,k]) for k in ["n","movable_slots","day_equal_delta","q025","q50","q975","above_fraction"]}
            for tag in ["origin_vector","protocol_6h","session_shift","side_scale_target"]}
    save_json(out/"handoff.json",dict(frozen_choices=f["decisions_sha"],role_descriptions=possible,
        gate_rows=f["gate_rows"],dates=len(f["evaluation_dates"]),native_replays=n["rows"],native_errors=n["failed"],
        gate_day_equal_paired=conditional,account_gate_controls=small_controls,
        main_portfolio={r:{k:float(pt.loc[r,k]) for k in ["slots","fills","gates","active_orders","unknown_pairs","selected_known_net",
            "hard_known_net","total_delta","mean_daily_delta","ci025","ci975","moving_5_session_ci025","moving_5_session_ci975",
            "known_only_max_drawdown","filled_expected_shortfall5"]} for r in roles},pre_march_search_percentile=s["search_null_fraction"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--selection",type=Path)
    p.add_argument("--ablations",type=Path)
    a=p.parse_args()
    run(a.root,a.output,a.selection,a.ablations)
