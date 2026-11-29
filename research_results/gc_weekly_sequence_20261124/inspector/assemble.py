"""Compact real held-forward outcomes for the in-conversation comparison."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
DEST=Path(r"C:\Users\New\.codex\visualizations\2026\11\19\01a1f513-cab7-74b3-8bdf-3b14f1af8b74\gc-weekly-training.html")
MAP={"lstm":{"base":"Основная","no_break_feature":"Без входного прогноза слома","two_layers":"Два слоя",
     "low_lr":"Меньший начальный LR","step_lr":"Понижающийся LR","small_batch":"Меньший batch",
     "dropout0":"Без dropout","dropout35":"Увеличенный dropout","rolling4":"Обучение на последних 4 неделях",
     "orderless":"Без хронологического порядка","money_gradient":"Больший вес денежных целей",
     "wide":"64 скрытых канала","own_break":"Прогноз слома из отдельной недельной LSTM",
     "seed2":"Второе начальное состояние","seed2_no_break":"Второй старт без прогноза слома"},
     "mamba":{"core":"Основная","no_break":"Без входного прогноза слома","two_layers":"Два слоя",
     "lr_low":"Меньший начальный LR","lr_high":"Больший начальный LR","batch256":"Увеличенный batch",
     "dropout0":"Без dropout","dropout25":"Увеличенный dropout","decay_cycle":"Понижение LR и рестарт",
     "fresh":"Переобучение с нуля","ssl":"Прогноз следующей минуты","bricks":"24 физических пакета Renko",
     "hybrid":"Минуты и пакеты Renko","matched_lstm":"LSTM вместо SSD в той же модели","race":"Порядок слома и ценовой границы",
     "mean_cycle_lr":"Постоянный шаг, равный среднему в цикле","state32":"32 компоненты состояния",
     "batch256_double":"Большой batch и вдвое больше эпох","flat_break_source":"Слом с равным весом каждого входа",
     "nested_epochs":"Число эпох по предыдущей проверке","recent_only":"Обновление на последней неделе"}}


def pack(frame,weeks):
    known=frame.follow.notna()
    f=frame.follow.to_numpy();i=frame.opp.to_numpy()
    cost=-(f+i)/2.
    p=frame.p_follow
    actions=[np.where(p>=.5,1,-1),np.select([p>=.55,p<=.45],[1,-1],0),
             np.where(np.maximum(frame.ev_follow,frame.ev_invert)>0,np.where(frame.ev_follow>=frame.ev_invert,1,-1),0)]
    group=frame[known].groupby(["date","base","session_bucket","side"]).ngroup()
    prev=np.bincount(group)
    results=[]
    for a in actions:
        pf=np.bincount(group,weights=a[known]==1)/prev
        pi=np.bincount(group,weights=a[known]==-1)/prev
        control=np.zeros(len(frame))
        control[known]=pf[group]*f[known]+pi[group]*i[known]
        vals=np.where(known,np.select([a==1,a==-1],[f,i],0),0)
        results.append(np.stack([a!=0,(a!=0)&known,vals,np.maximum(vals,0),-np.minimum(vals,0),
                         np.where(known&(a!=0),cost,0),control],axis=1))
    out=[]
    for w in [None,*weeks]:
        mask=np.ones(len(frame),bool) if w is None else frame.week.eq(w).to_numpy()
        sub=frame[mask]
        heads=[len(sub)]
        for x,y in [("p_break","y_break"),("p_reach","y_reach"),("p_follow","y_follow")]:
            k=sub[x].notna()&sub[y].notna()
            score=round(float(roc_auc_score(sub.loc[k,y],sub.loc[k,x])),3) if sub.loc[k,y].nunique()==2 else None
            heads.extend([int(k.sum()),score])
        payload=[heads]
        for res in results:
            v=res[mask].sum(axis=0)
            payload.append([int(v[0]),int(v[1]),*[round(float(z),1) for z in v[2:]]])
        out.append(payload)
    return out


def config(family,name):
    if family=="mamba":
        cfg=json.loads((RUN/"mamba"/"runs"/name/"config.json").read_text())
    else:
        sys.path.insert(0,str(RUN/"lstm"))
        from network import RECIPES
        cfg=RECIPES[name].config()
    number=lambda x:str(x).replace(".",",")
    width=cfg.get("hidden",cfg.get("width"))
    use_risk=cfg.get("external_break",cfg.get("with_risk",True))
    schedule=cfg.get('schedule','step' if cfg.get('step_lr') else 'constant')
    description={'step':'делится пополам каждые две эпохи','cycle':'до 20% в каждом недельном цикле',
                 'calendar':'делится пополам после недель 12 и 25','constant':'постоянный'}[schedule]
    return ("Слоёв "+str(cfg["layers"])+" · ширина "+str(width)+" · batch "+str(cfg["batch"])+
            " · LR "+number(cfg["lr"])+" ("+description+") · dropout "+number(cfg["dropout"])+
            " · внешний прогноз слома "+("включён" if use_risk else "отключён"))


def main(preview):
    z=pd.read_parquet(RUN/"evaluation/ledger.parquet")
    z=z[z.common].copy()
    weeks=sorted(z.week.unique())
    payload=dict(weeks=weeks,families={})
    for family,title in [("mamba","Mamba-2"),("lstm","LSTM")]:
        aggregate=RUN/family/"predictions.parquet"
        group={}
        defaults=MAP[family]
        if aggregate.exists():
            frame=pd.read_parquet(aggregate,columns=["origin_id","variant","p_follow","p_break","p_reach","ev_follow","ev_invert"])
        else: frame=None
        for name,label in defaults.items():
            variant=("mamba_"+name) if family=="mamba" else name
            table=frame[frame.variant.eq(variant)] if frame is not None else pd.DataFrame()
            if len(table)!=44200:
                if preview and family=="mamba":
                    files=sorted((RUN/family/"runs"/name).glob("oof_*.parquet"))
                    if len(files)==44: table=pd.concat([pd.read_parquet(f) for f in files],ignore_index=True)
                if len(table)!=44200: continue
            matched=z.merge(table[["origin_id","p_follow","p_break","p_reach","ev_follow","ev_invert"]],
                            on="origin_id",validate="one_to_one")
            assert len(matched)==21391 and matched.week.nunique()==44
            group[label]=dict(config=config(family,name),rows=pack(matched,weeks))
        if group:payload["families"][title]=group
        if not preview:assert "Основная" in group and len(group)>=5,(title,list(group))
    assert payload["families"] and len(weeks)==44
    data=json.dumps(payload,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    template=(HERE/"template.html.in").read_text(encoding="utf-8")
    output=template.replace("__RESULTS__",data)
    assert len(output.encode("utf-8"))<1_000_000
    DEST.write_text(output,encoding="utf-8")
    print(str(DEST),len(output.encode("utf-8")),{k:len(v) for k,v in payload["families"].items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--preview",action="store_true")
    main(parser.parse_args().preview)
