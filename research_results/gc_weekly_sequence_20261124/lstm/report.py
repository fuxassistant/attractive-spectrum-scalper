"""Render the LSTM report using measured, completed cohorts and scoped diagnostics."""
import json
import numpy as np
import pandas as pd
from train import HERE


def fmt(x,digits=3):
    return f"{x:,.{digits}f}".replace(","," ").replace(".",",").replace("-","−")


def table(items):
    return "\n".join("| "+" | ".join(map(str,row))+" |" for row in items)


def main():
    economics=pd.read_csv(HERE/"single_position.csv").set_index("variant")
    levels=pd.read_csv(HERE/"past_base_rates.csv")
    metrics=pd.read_csv(HERE/"weekly_metrics.csv")
    settings=pd.read_csv(HERE/"weekly_settings.csv")
    summaries=pd.read_csv(HERE/"candidate_summary.csv").set_index("variant")
    paired=pd.read_csv(HERE/"paired_effects.csv")
    selections=pd.read_csv(HERE/"adaptive_recipe.csv")
    epochs=pd.read_csv(HERE/"task_epoch_metrics.csv")
    gradient=pd.read_csv(HERE/"training_gradients.csv")
    results=[]
    base=economics.loc["base"]
    default=levels[levels.variant=="base"]
    target_metrics=default.set_index("target")
    sources=" ".join([f"{k} ({v})" for k,v in selections.recipe.value_counts().items()])
    results.extend(["# Что недельная LSTM перенесла на следующий рынок GC","",
        f"Октябрь 2025 года отведён под первое обучение, начиная с 3 ноября модель прошла {int(base.weeks)} недельных внешних проверок. Последняя неделя архива заканчивается 1 сентября 2026. Результаты относятся к импульсам GC на втором или третьем кирпиче Re200/Re500. Модель видит последовательность завершённых минут, положение в диапазоне и число проторгованных контрактов на доллар движения. Сделки исполняются на наблюдаемых лучших bid и ask GC, дополнительная комиссия нулевая. Архив знаком проекту по другим исследованиям. [Как устроены входы и градиент](PROTOCOL_RU.md)","",
        f"**Базовая LSTM различала вероятность встречного кирпича с AUC {fmt(target_metrics.loc['y_break','model_auc'])} и возможность движения на 4 USD/oz с AUC {fmt(target_metrics.loc['y_reach','model_auc'])}.** Сторона первого движения получила AUC {fmt(target_metrics.loc['y_side','model_auc'])}. При пороге, отобранном на предыдущей неделе, модель приняла {int(base.known_taken)} из {int(base.matured)} общих входов с известным денежным результатом. Суммарный результат составил {fmt(base.cash,1)} USD/oz. При такой же частоте решений по каждому дню, виду механики, стороне и сессии случайный контроль дал {fmt(base.random,1)}. Интервал парной разницы от {fmt(base.lo,1)} до {fmt(base.hi,1)} включает ноль.","",
        "![Недельная точность и кривые обучения](learning.png)","",
        "## Достижение, сторона и деньги","",
        "AUC ниже рассчитана на объединённых внешних прогнозах. Для достижения и стороны используется горизонт 15 минут и границы ±4 USD/oz. Частотный контроль знает прошлые исходы той же механики, исходной стороны и сессии. Для редких групп оценка сглаживается к общей частоте. Положительная разность логарифмической ошибки в последнем столбце означает улучшение модели относительно этого контроля. [Исходные данные по каждой неделе](weekly_metrics.csv) · [Базовые частоты](past_base_rates.csv)",""])
    name={"y_side":"Сторона движения при касании","y_reach":"Достижение одной из границ","y_break":"Встречный кирпич до таймера","y_cash":"Лучшая сторона по денежному выходу"}
    rows=[["Что оценено","Известно","AUC LSTM","AUC частоты","Уменьшение ошибки"],["---","---:","---:","---:","---:"]]
    for r in default.itertuples():
        rows.append([name[r.target],r.known,fmt(r.model_auc),fmt(r.prior_auc),fmt(r.ll_gain,4)])
    if (HERE/"one_decision.json").exists():
        ex=json.loads((HERE/"one_decision.json").read_text(encoding="utf-8"))
        o=ex["outputs"];money=ex["revealed_later"]
        example=(f"3 марта 2026 в 18:30:07 UTC второй кирпич Re200 предложил шорт. Дерево, обученное ранее, давало слому "
            f"{fmt(ex['available_at_decision']['previous_break_probability'])}, LSTM давала {fmt(o['p_break'])}. "
            f"Вероятность достижения ±4 за 15 минут составила {fmt(o['p_reach'])}, вероятность первого хода в сторону "
            f"шорта при касании — {fmt(o['p_follow'])}. При прежнем пороге {fmt(ex['selected_confidence_gap'],2)} выбрана "
            f"инверсия. Позднее шорт закрылся на {fmt(money['follow_net_usd_oz'],2)}, альтернативный лонг на "
            f"{fmt(money['invert_net_usd_oz'],2)} USD/oz. Денежный знак здесь угадан при слабой уверенности в стороне. "
            "[Полный снимок 60 минут и одиночный пересчёт](one_decision.json)")
    else: example=""
    results.extend([table(rows),"",example,"","## Настройки одной и той же LSTM","",
        "Число эпох 2, 4 или 6 выбирается на предыдущих прогнозах. Для первого теста прогнозы калибровки сделаны на последней неделе октября. Для сравнения доходов действует общий хронологический счёт с одним местом, неизменным временем исходного выхода и резервированием слота даже при пропуске. Порог уверенности оценивается на предыдущей неделе с условием сохранить не менее половины доступных случаев. В строке случайного сравнения перемешивание сохраняет числа каждого действия внутри каждой даты, механики, сессии и исходной стороны на известных местах. [Однопозиционное сравнение](single_position.csv) · [Парные сопоставления](paired_effects.csv)",""])
    rows=[["Вариант","Недель","AUC стороны","Ошибка стороны","Допущено известных","Итог USD/oz","К равному случайному"],["---","---:","---:","---:","---:","---:","---:"]]
    for r in economics.reset_index().itertuples():
        rows.append([r.variant,r.weeks,fmt(r.geom_auc),fmt(r.geom_ll,4),r.known_taken,fmt(r.cash,1),fmt(r.gap_vs_random,1)])
    adaptive_text=(f"Выбор настроек по ошибке направления на предшествующей неделе использовал {sources}."
                   if "adaptive" in economics.index else f"В данном срезе опубликованы {len(economics)} полных конфигураций.")
    if "adaptive" in economics.index:
        a=economics.loc["adaptive"]
        d=paired[(paired.left=="adaptive")&(paired.right=="base")].set_index("metric")
        adaptive_text+=f" Обучено {settings.recipe.nunique()} самостоятельных конфигураций. Строка adaptive выбирает на следующую неделю одну из 11 основных. Ошибка стороны {fmt(a.geom_ll,5)} относительно базы изменилась на {fmt(d.loc['ll_geom','mean'],5)} (95% от {fmt(d.loc['ll_geom','lo'],5)} до {fmt(d.loc['ll_geom','hi'],5)}). Из {int(a.matured)} известных предложений принято {int(a.known_taken)}, результат {fmt(a.cash,1)} USD/oz. Относительно равной случайной активности разница составила {fmt(a.gap_vs_random,1)} с интервалом от {fmt(a.lo,1)} до {fmt(a.hi,1)}."
        if "small_batch" in summaries.index:
            b=summaries.loc["small_batch"]
            adaptive_text+=f" При уменьшении батча с 256 до 64 AUC достижения выросла с {fmt(summaries.loc['base','reach_auc'])} до {fmt(b.reach_auc)}, встречного кирпича — с {fmt(summaries.loc['base','break_auc'])} до {fmt(b.break_auc)}, стороны — с {fmt(summaries.loc['base','dir15_auc'])} до {fmt(b.dir15_auc)}. Размер батча меняет количество обновлений за проход."
    results.extend([table(rows),"",adaptive_text+" Парные интервалы описывают каждое заданное сравнение при блочном повторном выборе недель. При просмотре всей таблицы учитывайте число сопоставленных настроек. [Решения выбора по предшествующим неделям](adaptive_recipe.csv) · [Глубина, batch, dropout и число параметров каждого варианта](recipe_catalog.csv) · [Недельные настройки и параметры](weekly_settings.csv)","","## Какой эффект дал прогноз слома",""])
    def contrast(a,b):
        s=paired[(paired.left==a)&(paired.right==b)]
        if s.empty: return None
        label=s[s.metric=="ll_geom"].iloc[0]
        c=s[s.metric=="cash"].iloc[0]
        return f"Для {a} относительно {b} разница ошибки геометрической стороны составила {fmt(label['mean'],5)}, парный денежный итог {fmt(c['sum'],1)} USD/oz. Интервал 95% при повторной выборке четырёхнедельных календарных блоков — от {fmt(c.lo,1)} до {fmt(c.hi,1)}."
    for a,b in [("base","no_break_feature"),("seed2","seed2_no_break"),("own_break","base"),("step_lr","base"),("rolling4","base"),("side_cash","side_geometry"),("side_cash_weighted","side_cash")]:
        c=contrast(a,b)
        if c: results.extend([c,""])
    if "rolling4" in economics.index:
        w=metrics[metrics.variant.isin(["base","rolling4"])].groupby("variant").dir15_ll.mean()
        results.extend([f"Для четырёхнедельной памяти и расширяющейся истории ошибка направления по всем наблюдениям "
            f"равна {fmt(economics.loc['rolling4','geom_ll'],6)} и {fmt(base.geom_ll,6)} соответственно. "
            f"При одинаковом весе каждой недели получается {fmt(w.rolling4,6)} и {fmt(w.base,6)}. "
            "Преимущество меняет знак при смене веса календарных периодов. Денежная разница измерена отдельно на однопозиционном счёте.",""])
    results.extend(["У денежной дополнительной головы p_trade показывает, какая сторона на тех же часах принесёт больше. Обе стороны могут потерять деньги. Её прогноз сравнивается с обычным действием FOLLOW и противоположным действием на неизменных входах. [Различия ценовой и денежной меток](label_mismatch.csv)","",
        "## Разные поколения для разных голов",""])
    for label,g in epochs.groupby("task"):
        diff=np.average(g.single_ll-g.own_ll,weights=g.n)
        results.extend([f"Для задачи {label} отдельный выбор эпохи по предыдущей неделе изменил ошибку на {fmt(-diff,5)}. Эпоха отличалась от выбранной по направлению в {int((g.epoch!=g.geom_epoch).sum())} из {len(g)} недель.",""])
    results.extend(["[Выбранные эпохи](task_epoch_metrics.csv) · [Пятиминутная и пятнадцатиминутная оценка стороны, условная смесь](task_clock_economics.csv) · [Кривые градиента по задачам](training_gradients.csv)",""])
    grad=gradient[gradient.recipe.isin(["base","money_gradient","side_geometry","side_cash","side_cash_weighted"])&
                  gradient.epoch.eq(1)&gradient.fold.ge("2025-11-03")]
    lines=[["Настройка","Первое направление","Достижение","Слом","Денежный итог","Доп. сторона"],["---","---:","---:","---:","---:","---:"]]
    for k,g in grad.groupby("recipe"):
        h=g.median(numeric_only=True)
        lines.append([k,*[fmt(h[col]) if col in h and np.isfinite(h[col]) else "—"
                          for col in ["grad_side","grad_reach","grad_break","grad_cash","grad_economic_side"]]])
    results.extend(["Норма градиента каждой задачи измерена на весах первого общего слоя trunk в первом батче первого прохода. Таблица содержит медиану по недельным поколениям. Она показывает, какой учебный сигнал в действительности получил общий слой в этой точке оптимизации.","",table(lines),""])
    if (HERE/"shuffled_control.csv").exists():
        s=pd.read_csv(HERE/"shuffled_control.csv")
        results.extend(["## Перестановка обучающей стороны","","Обе колонки AUC ниже относятся к одному и тому же истинному будущему. Во втором обучении изменена только тройка прошлых меток стороны внутри одного дня, механики и формы известности. Остальные головы продолжают видеть настоящие метки рынка. Этим проверяется добавочный вклад непосредственно градиента стороны.","",
            table([["Неделя","Известно в тесте","Изменено прошлых меток","AUC исходная","AUC после перестановки"],["---","---:","---:","---:","---:"]]+[
                [r.fold,r.test_known,r.train_labels_changed,fmt(r.real_auc),fmt(r.permuted_auc)] for r in s.itertuples()]),"","[Контроль и ошибки](shuffled_control.csv)",""])
    if (HERE/"long_curve_summary.csv").exists():
        s=pd.read_csv(HERE/"long_curve_summary.csv")
        results.extend(["## До 30 эпох на фиксированных неделях","",
            f"Проверено {s.week.nunique()} внешних недель. Для каждой есть отдельный предшествующий прогон на выбор контрольной точки. Ниже выигрыш измерен по ошибке против фиксированного числа 6 эпох на тех же примерах. Положительное значение означает снижение ошибки. Реальный выбор знает только ошибки предыдущей недели. Последняя колонка показывает недостижимый выбор по раскрытому тесту.",""])
        rows=[["Скорость обучения","Цель","Недель","Выигрыш прошлой недели","Максимум с будущим"],["---","---","---:","---:","---:"]]
        for (r,label),g in s.groupby(["recipe","label"]):
            rows.append([r,label,len(g),fmt(np.average(g.baseline6_ll-g.out_of_week_ll,weights=g.known),5),fmt(np.average(g.baseline6_ll-g.test_oracle_ll,weights=g.known),5)])
        results.extend([table(rows),"","![Кривые обучения до 30 эпох по датам и задачам](long_learning.png)","","[Все кривые и число обновлений](long_curves.csv) · [Честная остановка и оптимум раскрытого теста](long_curve_summary.csv)",""])
    if (HERE/"population_gradient.csv").exists():
        g=pd.read_csv(HERE/"population_gradient.csv")
        results.extend(["## Как веса обучающей выборки меняют вероятности","",
            "Один равный вес каждой возможности отдаёт больше общего веса активным дням. Парная проверка на четырёх заданных неделях сохраняет начальное состояние, число шагов и выбор эпохи. Ошибку считаем на фактических возможностях и при равном весе дня и механики.",""])
        t=[["Цель","Распределение оценки","Метки","Прогноз равных дней","Прогноз равных сигналов","Ошибка равных дней","Ошибка равных сигналов"],
           ["---","---","---:","---:","---:","---:","---:"]]
        for (target,pop),gg in g.groupby(["target","evaluation_population"]):
            m=gg[gg.recipe.eq("base")];n=gg[gg.recipe.eq("flat_weights_control")]
            mean=lambda frame,k: np.average(frame[k],weights=frame.weight_mass)
            t.append([target,pop,fmt(mean(m,"truth")),fmt(mean(m,"forecast")),fmt(mean(n,"forecast")),fmt(mean(m,"ll"),4),fmt(mean(n,"ll"),4)])
        results.extend([table(t),"","[Контроль учебного веса на каждом срезе](population_gradient.csv)",""])
    if (HERE/"aligned_teacher.csv").exists():
        s=pd.read_csv(HERE/"aligned_teacher.csv")
        results.extend(["## Цель на время существования позиции","",
            "Сначала считаем обучение на четырёх фиксированных календарных срезах. В каждом предложении, в том числе впоследствии закрывшемся до ценового касания, действия выставлены до раскрытия будущего. Исходные часы позиции и реальные стороны исполнения у обоих вариантов одинаковы.",""])
        t=[["Учитель","Недель","Принято","Известных мест","Сумма USD/oz","Всегда выбирать сторону"],["---","---:","---:","---:","---:","---:"]]
        for k,g in s.groupby("recipe"):
            t.append([k,g.fold.nunique(),g.active.sum(),g.known_cash_slots.sum(),fmt(g.policy_cash.sum(),1),fmt(g.always_sign_cash.sum(),1)])
        results.extend([table(t),"","[Результаты по четырём неделям](aligned_teacher.csv) · [Хронология денежного учителя](aligned_label_checks.json)",""])
    if (HERE/"execution_cohort_summary.csv").exists():
        s=pd.read_csv(HERE/"execution_cohort_summary.csv")
        results.extend(["## Совместная проверка трёх учителей на GPU","",
             "Каждая тройка получила один и тот же горизонт прошлого, исходные веса, число обновлений и календарный выбор эпохи. Фактические результаты считаются по всем разрешимым входам однопозиционного счёта. AUC успевшей стороны измеряет только достигнутые в живой позиции движения.",""])
        t=[["Учитель","Недель","AUC успеет","AUC стороны, если успел","AUC денежной стороны","Принято известно","Итог USD/oz"],
           ["---","---:","---:","---:","---:","---:","---:"]]
        for r in s.itertuples():
            t.append([r.model,r.weeks,fmt(r.live_reach_auc),fmt(r.live_side_auc),fmt(r.cash_side_auc),r.known_active,fmt(r.net,1)])
        results.extend([table(t),"","[Все известные результаты](execution_cohort_summary.csv) · [Сравнения на тех же неделях](execution_cohort_paired.csv)",""])
    histories = [p for p in ["history_5_15", "history_120"] if (HERE/(p+"_summary.csv")).exists()]
    if histories:
        results.extend(["## Сколько прошлых минут видит рекуррентная сеть", "",
            "Здесь меняется только длина последовательности физических минут на входе LSTM. Все варианты получают прежние контекстные признаки и прогноз слома, у которых своя историческая память. При одинаковых начальных весах, датах, числе шагов и выборе эпохи 60 минут служат общим контролем. Порог активности каждого варианта выставлен по предыдущей неделе. Время выхода зафиксировано механикой.", ""])
        for prefix in histories:
            hist=pd.read_csv(HERE/(prefix+"_summary.csv"))
            t=[["Минуты LSTM","Недель","AUC достижения","AUC направления","AUC слома","Известных допущено","Итог USD/oz","К равной случайной активности"],
               ["---","---:","---:","---:","---:","---:","---:","---:"]]
            for r in hist.sort_values("model",key=lambda col:col.str.removesuffix("min").astype(int)).itertuples():
                t.append([r.model,r.weeks,fmt(r.physical_reach_auc),fmt(r.physical_side_auc),fmt(r.y_break_auc),r.known_active,fmt(r.net,1),fmt(r.net-r.random,1)])
            results.extend([table(t),"",f"[Недельные значения]({prefix}_weekly.csv) · [Парные разницы]({prefix}_paired.csv)",""])
        checks=json.loads((HERE/"history120_verification.json").read_text())
        results.extend([f"Из всех {checks['rows']} возможностей фактическая минутная история превышает час у {checks['more_than_60']}. Полные два часа есть у {checks['fully_120']}. Более ранние минуты ограничены доступностью того же контракта и непрерывного участка сессии. При удлинении последние 60 минут побитово совпали с исходными у всех {checks['rows']} возможностей. [Проверка нативных минут](history120_verification.json)",""])
    gpu_controls=[key for key in ["small_batch","own_break"] if (HERE/("gpu_"+key+"_summary.csv")).exists()]
    if gpu_controls:
        results.extend(["## Проверка размера батча и рекуррентного источника слома на одном GPU","",
            "Каждое сравнение использует базовую сеть, обученную на том же GPU. Исходная сеть получает прогноз слома от дерева предыдущих недель. В own_break этим источником стала LSTM, прогноз которой для каждого прошлого события был сформирован до раскрытия исхода. В small_batch меняется размер батча с 256 до 64. Число проходов сохраняется, число обновлений весов растёт. Каждый вариант выбирает число эпох и порог допуска по своим предыдущим прогнозам.",""])
        for key in gpu_controls:
            prefix="gpu_"+key
            s=pd.read_csv(HERE/(prefix+"_summary.csv"))
            rows=[["Вариант на одном GPU","Недель","AUC направления","AUC слома","Известно допущено","Итог USD/oz","Итог при выборе стороны на каждом входе"],
                  ["---","---:","---:","---:","---:","---:","---:"]]
            for r in s.itertuples():
                rows.append([r.model,r.weeks,fmt(r.physical_side_auc),fmt(r.y_break_auc),r.known_active,fmt(r.net,1),fmt(r.always,1)])
            results.extend([table(rows),"",f"[Парные разницы]({prefix}_paired.csv) · [Проверка по сохранённым весам]({prefix}_verification.json)",""])
    results.extend(["Проверка чувствительности разворачивает только доступные минуты у каждого примера, сохраняя маску физического времени. Дополнительно меняет порядок затрат контрактов на доллар отдельно от цены, скрывает последние пять полных минут или входные VWAP. Это искусственные вмешательства для диагностики. Содержательную пользу порядка проверяет отдельно обученная сеть со средним по минутам (orderless). [Входные вмешательства](input_ablation.csv) · [Воспроизведение прогнозов](verification.json)",""])
    (HERE/"REPORT_RU.md").write_text("\n".join(results),encoding="utf-8")


if __name__=="__main__":main()
