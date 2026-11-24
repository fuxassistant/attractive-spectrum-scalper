"""Comparable model-side scores for each completed primary training recipe; no partial folds."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def number(v,digits=4):
    return f'{v:.{digits}f}'.replace('.',',') if np.isfinite(v) else '—'


def main():
    rows=[];core_m=pd.read_csv(HERE/'mamba/summary.csv').set_index('variant')
    for folder in sorted((HERE/'mamba/runs').iterdir()):
        if not (folder/'predictions.parquet').is_file():continue
        key='mamba_'+folder.name
        if key not in core_m.index:continue
        cs=json.loads((folder/'config.json').read_text()) if (folder/'config.json').exists() else {}
        m=core_m.loc[key]
        rows.append(dict(family='Mamba',name=folder.name,width=cs.get('width',24),layers=cs.get('layers',1),
              dropout=cs.get('dropout',.1),batch=cs.get('batch',128),lr=cs.get('lr',.001),
              schedule=cs.get('schedule','nested'),side_ll=m.dir_weekly_ll,side_auc=m.dir_pooled_auc,
              reach_auc=m.reach_pooled_auc,break_auc=m.break_pooled_auc))
    overview=pd.read_csv(HERE/'lstm/candidate_summary.csv').set_index('variant')
    catalog=pd.read_csv(HERE/'lstm/recipe_catalog.csv').set_index('name')
    scores=pd.read_csv(HERE/'lstm/weekly_metrics.csv')
    for name,cs in catalog.iterrows():
        if int(cs.scored_weeks)!=44 or name not in overview.index:continue
        m=overview.loc[name];weekly=scores[scores.variant==name]
        assert len(weekly)==44
        rows.append(dict(family='LSTM',name=name,width=cs.hidden,layers=cs.layers,dropout=cs.dropout,
              batch=cs.batch,lr=cs.lr,schedule='step' if cs.step_lr else 'constant',side_ll=weekly.dir15_ll.mean(),
              side_auc=m.dir15_auc,reach_auc=m.reach_auc,break_auc=m.break_auc))
    df=pd.DataFrame(rows);df.to_csv(HERE/'training_matrix.csv',index=False)
    text=['# Обучение по завершённым конфигурациям', '',
        'Первый месяц — октябрь 2025. В каждом сценарии ниже присутствуют все 44 внешние недели, включая последние два дня архива. В колонке потерь каждая неделя имеет равный вес. AUC вычислена по объединённым сигналам четырёх исходных механик. Разный вес насыщенных недель даёт разные цифры даже для одного прогноза. Уменьшение логарифмической ошибки означает улучшение вероятностей; для выбора стороны полезно сопоставлять также с постоянной вероятностью 0,5, у которой ошибка 0,693147.', '',
        'Основная Mamba‑2 получила 8 эпох на октябре и три эпохи на созревшем новом материале с повторением равной по числу выборки старых примеров перед каждой следующей неделей. У основной LSTM поколение начинает обучение с нуля на расширяющейся истории. Выбор 2, 4 или 6 эпох делается по предшествующим прогнозам. В отдельном парном опыте обе архитектуры получали одну и ту же траекторию обучения и почти одинаковое число параметров. Имена `matched_lstm` в первой группе обозначают контрольную замену вычислительного блока на LSTM при полностью сохранённом остальном протоколе.', '',
        '[Все входы, часы и цели](METHOD_RU.md) · [Mamba‑2 и замена её блока на LSTM](mamba/REPORT_RU.md) · [Расширяющаяся недельная LSTM](lstm/REPORT_RU.md) · [Полная таблица значений](training_matrix.csv)', '']
    for fam,title in [('Mamba','Семейство экспериментов Mamba‑2'),('LSTM','Семейство расширяющейся LSTM')]:
        g=df[df.family==fam].copy();g['priority']=~g.name.isin(['core','base']);g=g.sort_values(['priority','name'])
        text+=[f'## {title} · {len(g)} полных вариантов','',
           '| Конфигурация | Ширина × слои | Batch | Dropout | Начальный LR | Расписание | Ошибка стороны, средняя неделя | AUC стороны | AUC достижения | AUC слома |',
           '|---|---:|---:|---:|---:|---|---:|---:|---:|---:|']
        for r in g.itertuples():
            text.append(f'| `{r.name}` | {int(r.width)} × {int(r.layers)} | {int(r.batch)} | {number(r.dropout,2)} | {number(r.lr,4)} | {r.schedule} | {number(r.side_ll,6)} | {number(r.side_auc,3)} | {number(r.reach_auc,3)} | {number(r.break_auc,3)} |')
        text+=['']
    text+=['В варианте `direction_only` вспомогательные выходы скрыты в публикации, поскольку не получали обучающий градиент. Во всех вариантах деньги проверяются на собственных наблюдаемых сторонах нативного GC bid/ask. [Деньги на общих входах](evaluation/PRIMARY_RU.md) · [Поправка на сравнение нескольких конфигураций](search_uncertainty.csv) · [Выбор варианта по прошлым четырём неделям](search_selection.csv)']
    (HERE/'TRAINING_RU.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(df.groupby('family').size().to_string())


if __name__=='__main__':main()
