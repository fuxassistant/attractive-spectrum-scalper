"""Stage-by-stage loss derivatives for the frozen trading heads and the retest classifiers."""
from html import escape
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from experiments.poi_persistence.opportunity import snapshots
from experiments.poi_route_risk.prepare import CACHE, NS

PLAYER=Path("research_results/poi_persistence")
BASE=Path("research_results/poi_range_ssl")
OUT=Path("research_results/poi_atlas/trees")
START,END="2026-07-06","2026-08-31"
TASKS={
    "repeat":"Прибавка от повтора, R", "reverse":"Прибавка от разворота, R",
    "either":"Есть прибыльная сторона", "direction":"Прежняя сторона при одном победителе",
    "fill":"Лимит получит исполнение", "win":"Прибыль после исполнения"}


def heads():
    paths=pd.read_parquet(PLAYER/"paths.parquet",filters=[("latency_ms","==",100)])
    fx=pd.read_parquet(PLAYER/"features_at_signal.parquet",filters=[("latency_ms","==",100)])
    bundle=joblib.load(PLAYER/"activity_models.joblib")
    scores=pd.read_parquet(PLAYER/"score_at_signal.parquet").query(
        "rule=='learned_1' and latency_ms==100 and train_end_exclusive=='2026-06-01'").set_index("episode_id")
    for side,arm,rule,column in [(1,"repeat","signal_same_1","score_same_r"),(-1,"reverse","signal_flip_1","score_flip_r")]:
        ycols=["episode_id","decision_ns","incremental_pnl","risk","paid","entry_ns","exit_ns","reason","qty"]
        d=fx.merge(paths.loc[paths.rule.eq(rule),ycols],on=["episode_id","decision_ns"],validate="one_to_one",suffixes=("","_book"))
        np.testing.assert_allclose(d.risk,d.risk_book)
        model,fields=bundle["estimators"][side][0]["learned_1"]
        d["y"]=d.incremental_pnl/d.risk
        d["clock"]=d.decision_ns
        late=d.date.ge(START)&d.date.lt(END)
        np.testing.assert_allclose(model.predict(d.loc[late,fields]),scores.loc[d.loc[late,"episode_id"],column],
                                   rtol=0,atol=1.e-9)
        yield arm,model,d,fields,False
    table=snapshots()
    fields=["age","reclaimed","risk","loss","minute","spread","inside_fraction","deepest","highest","speed","vw60","vw300"]
    known=table[["same","flip"]].notna().all(axis=1)
    either=(table[["same","flip"]].max(axis=1)>1.e-8)
    unique=(table.same>1.e-8)^(table.flip>1.e-8)
    stored=pd.read_parquet(PLAYER/"opportunity_predictions.parquet")
    for arm,task,target,mask in [("either","either_profitable",either,known),
                                   ("direction","same_given_one_winner",table.same>1.e-8,known&unique)]:
        d=table.loc[mask].copy()
        d["y"]=target[mask].astype(int)
        d["clock"]=d.cut_ns
        train=d.split.eq("cal")
        model=HistGradientBoostingClassifier(max_iter=12,max_leaf_nodes=3,min_samples_leaf=24,
                  l2_regularization=3,early_stopping=False,random_state=711).fit(d.loc[train,fields],d.y[train])
        check=d.date.ge(START)&d.date.lt(END)
        saved=stored[stored.task.eq(task)&stored.arm.eq("path")].set_index("episode_id")
        np.testing.assert_allclose(model.predict_proba(d.loc[check,fields])[:,1],saved.loc[d.loc[check,"episode_id"],"p"],atol=1.e-10,rtol=0)
        yield arm,model,d,fields,True
    d=pd.read_parquet(BASE/"single_paths.parquet")
    bundle=joblib.load(BASE/"single_models.joblib")["models"]
    for arm,task,mask in [("fill","fill",d.filled.ge(0)),("win","win_after_fill",d.filled.eq(1)&d.pnl.notna())]:
        sample=d[d.eligible & mask].copy()
        sample["y"]=sample.filled if arm=="fill" else sample.pnl.gt(0).astype(int)
        sample["clock"]=sample.visit_ns
        saved=bundle[("ssl",task)]
        yield arm,saved["model"],sample,saved["fields"],True


def trace(model,x,y,binary):
    """Raw score before fitting tree j and exact negative derivative with respect to that score."""
    start=np.full(len(x),float(model._baseline_prediction.ravel()[0]))
    if binary:
        after=[z[:,1] for z in model.staged_predict_proba(x)]
        raw=np.column_stack([start,*[np.log(p/(1-p)) for p in after]])
        pred=1/(1+np.exp(-raw))
        np.testing.assert_allclose(pred[:,-1],model.predict_proba(x)[:,1],rtol=0,atol=1.e-10)
        loss=np.logaddexp(0.,raw)-y[:,None]*raw
    else:
        raw=np.column_stack([start,*model.staged_predict(x)])
        pred=raw
        np.testing.assert_allclose(raw[:,-1],model.predict(x),rtol=0,atol=1.e-10)
        loss=.5*(raw-y[:,None])**2
    grad=y[:,None]-pred
    return grad,loss,raw,pred


def examples(d,g,pred,binary,name):
    # Evaluate the correction still requested at the last stage, on distinct rows.
    rng=np.random.default_rng(777)
    chosen=[];idx=np.arange(len(d))
    for label,t in [("Минимум",g.min()),("Медиана",np.median(g)),("Максимум",g.max()),("Случай",None)]:
        eligible=np.setdiff1d(idx,[i for _,i in chosen])
        i=rng.choice(eligible) if t is None else eligible[np.argmin(np.abs(g[eligible]-t))]
        chosen.append((label,int(i)))
    fig,axes=plt.subplots(2,2,figsize=(11,6.8),layout="constrained")
    receipts=[]
    for ax,(label,i) in zip(axes.flat,chosen):
        r=d.iloc[i]; stamp=int(r.clock)
        cols=["t","bid","ask","seg"]
        s=pd.read_parquet(CACHE/r.date/"seconds.parquet",columns=cols,
                          filters=[("t",">=",stamp-120*NS),("t","<=",stamp+90*NS)])
        k=s.t.searchsorted(stamp,"right")-1
        origin=(s.iloc[k].bid+s.iloc[k].ask)*.5
        s=s[s.seg.eq(s.iloc[k].seg)]
        t=(s.t-stamp)/NS
        mid=(s.bid+s.ask)*.5-origin
        ax.axvspan(0,90,color="#f2eada",alpha=.8)
        ax.plot(t,mid,color="#264e63",lw=1.25)
        ax.fill_between(t,s.bid-origin,s.ask-origin,color="#648da0",alpha=.15)
        ax.axvline(0,color="#555",ls=":",lw=1)
        h=pd.Timestamp(stamp,tz="UTC").strftime("%d.%m %H:%M:%S")
        ax.set_title(f"{label}  ·  {h} UTC   ·   g = {g[i]:+.2f}",size=10,loc="left",weight="bold")
        ax.set_xlabel(f"секунды от решения   ·   прогноз {pred[i]:.2f}   ·   метка {r.y:.2f}",fontsize=9)
        ax.set_ylabel("изменение mid, USD/oz",fontsize=9)
        ax.spines[["right","top"]].set_visible(False);ax.grid(alpha=.16)
        receipts.append(dict(head=name,case=label,episode_id=r.episode_id,clock=stamp,side=int(r.side),
                             date=r.date,gradient=g[i],prediction=pred[i],target=r.y))
    fig.suptitle(TASKS[name]+"\nОстаток после последнего дерева. Справа от точки решения виден исходный ценовой путь.",
                 fontsize=13)
    fig.savefig(OUT/f"{name}_cases.png",dpi=117);plt.close(fig)
    return receipts


def curve_plot(stages):
    fig,axes=plt.subplots(2,3,figsize=(12,6.5),layout="constrained")
    for ax,(head,label) in zip(axes.flat,TASKS.items()):
        group=stages[stages["head"].eq(head)]
        for role,color,title in [("train","#257968","обучение"),("audit","#aa4c42","8 недель")]:
            s=group[group.period.eq(role)]
            ax.plot(s.stage,s.loss,color=color,label=title,lw=2)
        ax.set_title(label,loc="left",fontsize=10.5);ax.set_xlabel("число деревьев")
        ax.set_ylabel("½ MSE, R²" if head in ("repeat","reverse") else "log loss")
        ax.spines[["right","top"]].set_visible(False);ax.grid(alpha=.18)
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.suptitle("Исправление ошибок по мере добавления деревьев",fontsize=16)
    fig.savefig(OUT/"loss.png",dpi=130);plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    stages=[]; weeks=[]; cases=[]; inputs=[]; concentration=[]
    for name,model,table,fields,binary in heads():
        for role,mask in [("train",table.date.lt("2026-06-01")),
                          ("audit",table.date.ge(START)&table.date.lt(END))]:
            d=table[mask & table.y.notna()].copy().sort_values(["date","clock","episode_id","side"]).reset_index(drop=True)
            y=d.y.to_numpy(float); g,loss,raw,pred=trace(model,d[fields],y,binary)
            for stage in [0,raw.shape[1]-1]:
                delta=np.abs(g[:,stage]); square=delta**2
                for fraction in (.01,.05,.10):
                    n=max(1,int(np.ceil(len(d)*fraction))); ix=np.argsort(delta)[-n:]
                    concentration.append(dict(head=name,period=role,stage=stage,fraction=fraction,n=n,
                        fraction_abs_gradient=delta[ix].sum()/delta.sum(),
                        fraction_squared_gradient=square[ix].sum()/square.sum(),max_abs=delta.max(),
                        median_abs=np.median(delta),positive_fraction=np.mean(g[:,stage]>0)))
            for j in range(raw.shape[1]):
                step=raw[:,j+1]-raw[:,j] if j+1<raw.shape[1] else None
                stages.append(dict(head=name,period=role,stage=j,n=len(y),days=d.date.nunique(),
                    loss=loss[:,j].mean(),signed_negative_gradient=g[:,j].mean(),abs_gradient=np.abs(g[:,j]).mean(),
                    mean_abs_step=np.abs(step).mean() if step is not None else np.nan,
                    aligned=float((step*g[:,j]>0).mean()) if step is not None else np.nan))
            if role=="train":
                if binary:
                    np.testing.assert_allclose(pred[:,0].mean(),y.mean(),atol=1.e-9)
                else:
                    np.testing.assert_allclose(raw[0,0],y.mean(),atol=1.e-8)
                continue
            week=pd.to_datetime(d.date).dt.to_period("W-SUN").dt.start_time
            for wk,jj in d.groupby(week).groups.items():
                ix=np.asarray(jj)
                weeks.append(dict(head=name,week=str(wk.date()),n=len(ix),baseline=loss[ix,0].mean(),
                    final=loss[ix,-1].mean(),target=y[ix].mean(),forecast=pred[ix,-1].mean(),
                    negative_gradient=g[ix,-1].mean(),abs_gradient=np.abs(g[ix,-1]).mean()))
            cases+=examples(d,g[:,-1],pred[:,-1],binary,name)
        # Split counts describe model use. They are neither derivatives nor causal importance.
        for stage,trees in enumerate(model._predictors,1):
            for tree in trees:
                for node in tree.nodes[tree.nodes["is_leaf"]==0]:
                    inputs.append(dict(head=name,stage=stage,feature=fields[node["feature_idx"]],gain=node["gain"]))
    df=pd.DataFrame(stages)
    df.to_csv(OUT/"stages.csv",index=False);pd.DataFrame(weeks).to_csv(OUT/"weeks.csv",index=False)
    pd.DataFrame(concentration).to_csv(OUT/"tails.csv",index=False)
    pd.DataFrame(cases).to_csv(OUT/"cases.csv",index=False);pd.DataFrame(inputs).to_csv(OUT/"used_splits.csv",index=False)
    curve_plot(df)
    summary=[]; html=[]
    for name,title in TASKS.items():
        d=df[df["head"].eq(name)]
        tr=d[d.period.eq("train")]; ev=d[d.period.eq("audit")]
        summary.append(dict(head=name,train_n=int(tr.n.iat[0]),audit_n=int(ev.n.iat[0]),
            train_before=tr.loss.iat[0],train_after=tr.loss.iat[-1],
            before=ev.loss.iat[0],after=ev.loss.iat[-1],residual=ev.signed_negative_gradient.iat[-1]))
        html.append(f"<section><h2>{escape(title)}</h2><p>Обучение, {tr.n.iat[0]} строк: {tr.loss.iat[0]:.4f} → {tr.loss.iat[-1]:.4f}. "
            f"Восемь недель, {ev.n.iat[0]} строк: {ev.loss.iat[0]:.4f} → {ev.loss.iat[-1]:.4f}. "
            f"Средняя оставшаяся поправка {ev.signed_negative_gradient.iat[-1]:+.3f}.</p>"
            f"<a href='{name}_cases.png'><img loading='lazy' src='{name}_cases.png' alt='Четыре рыночных эпизода'></a></section>")
    pd.DataFrame(summary).to_csv(OUT/"summary.csv",index=False)
    intro="""<p>Для выбора повтора и разворота дерево исправляет остаток <b>g = исполненный добавочный результат в R минус текущая оценка</b>. После стопа отрицательный остаток просит снизить ценность новой сделки. Во всех четырёх классификаторах g = метка − вероятность. Поправка действует на логарифм шансов. Положительный знак означает, что обучающий пример просит поднять оценку именно своей задачи. Сильная поправка у признака заполнения заявки ничего не говорит о прибыли следующей позиции.</p><p>Линия обучения восстанавливается по сохранённым деревьям и их фактическим последовательным выходам. Два классификатора повторного теста восстановлены по исходному рецепту и сверены с сохранёнными прогнозами. Красная линия показывает ошибку на более поздних датах, её производные не применялись к весам. 0 — константный прогноз до первого дерева. Примеры выбраны по остатку на последней стадии. В некоторых графиках путь перед и после сигнала занимает до 120 и 90 секунд соответственно, полный срок метки может быть длиннее.</p>"""
    body="""<!doctype html><html lang='ru'><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>Градиент деревьев</title><style>body{font:18px/1.5 system-ui;background:#f6f7f3;color:#172f30;max-width:1000px;margin:auto;padding:24px}img{width:100%;height:auto}a{color:#15586b}section{border-top:1px solid #bacbc6;padding:14px 0}h1{line-height:1.15}</style><main><a href='../learning.html'>← Атлас обучения</a><h1>Какие ошибки исправляло каждое дерево</h1>"""
    links=" · ".join(f"<a href='{key}.csv'>{label}</a>" for key,label in [("stages","Все стадии и согласие с шагом"),("weeks","Результат по неделям"),("cases","Время и метки эпизодов"),("tails","Вклад крайних остатков"),("used_splits","Использованные разветвления")])
    (OUT/"index.html").write_text(body+intro+"<img src='loss.png' alt='Кривые обучения и проверки'><p>"+links+"</p>"+"".join(html)+"</main></html>",encoding="utf8")


if __name__=="__main__":
    with threadpool_limits(2):
        main()
