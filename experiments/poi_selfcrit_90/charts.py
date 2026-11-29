"""Separate decision-time and post-outcome charts for actual parent take-profits."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

from experiments.poi_exit_reentry.replay import load_native
from experiments.poi_route_risk.prepare import CACHE, NS, ROOT


OUT = Path("research_results/poi_selfcrit_90")
REVIEW = OUT / "review"
KEY = ["episode_id", "lag_min"]
MIN = 60 * NS
BLUE, GREEN, RED, ORANGE = "#28698b", "#22796e", "#9f3954", "#ca7933"
INK = "#243b50"


def utc(t, precise=False):
    if int(t) <= 0:
        return "—"
    out = pd.Timestamp(int(t), unit="ns", tz="UTC")
    return out.strftime("%H:%M:%S.%f")[:-3] if precise else out.strftime("%H:%M:%S")


def number(value, digits=2, signed=False):
    if not np.isfinite(value):
        return "?"
    return format(value, f"+.{digits}f" if signed else f".{digits}f")


def joined():
    checkpoints = pd.read_parquet(OUT / "checkpoints.parquet")
    episodes = pd.read_parquet(OUT / "episodes.parquet")
    checkpoints = checkpoints.merge(
        episodes[["episode_id"] + [c for c in episodes if c not in checkpoints]],
        on="episode_id", validate="many_to_one"
    )
    econ = pd.read_parquet(OUT / "econ_paths.parquet").query("split == 'test'")
    # The actual selected width determines the held inventory and monetary risk.
    native = ["side","entry_ns","entry_px","parent_cash","risk","tp_ns","tp_px","origin_id"]
    frame = econ.merge(checkpoints.drop(columns=[c for c in native if c in checkpoints]),
                       on=KEY, validate="one_to_one", suffixes=("", "_map"))
    return frame


def select(frame):
    # Prefer active +3 minute re-evaluations. Permit other scheduled survivors if
    # the return or the tight monetary stop makes +3 inapplicable.
    live = frame[frame.protected_live & frame.decision_fill_ns.gt(0)].copy()
    live["distance"] = (live.lag_min - 3).abs()
    candidates = live.sort_values(["distance","lag_min","episode_id"]).drop_duplicates("episode_id")
    candidates = candidates.copy()
    candidates["difference"] = (candidates.hold_inc - candidates.close_inc) / candidates.risk
    candidates = candidates.sort_values(["difference","checkpoint_ns","episode_id"])
    chosen = {}
    def take(pool, reason):
        pool = pool[~pool.episode_id.isin(chosen)]
        if len(pool):
            row = pool.iloc[0]
            chosen[row.episode_id] = (int(row.lag_min), reason)
    known = candidates.dropna(subset=["difference"])
    take(known, "worst paired protected hold vs delayed close")
    take(known.iloc[::-1], "best paired protected hold vs delayed close")
    median = (known.difference - known.difference.median()).abs()
    take(known.loc[median.sort_values(kind="stable").index], "median paired difference")
    take(candidates[candidates.outcome.eq("UNKNOWN") | candidates.hold_inc.isna()],
         "unknown diagnostic or economic branch")
    friction = "friction" if "friction" in candidates else "x_friction"
    def diverse(column, values, label):
        for v in values:
            included = candidates[candidates.episode_id.isin(chosen)]
            if len(chosen)<6 and v not in set(included[column]):
                take(candidates[candidates[column].eq(v)], label)
    diverse("side", (1,-1), "missing trade direction")
    diverse(friction, (1,0), "missing friction state")
    if len(chosen)<6:
        giveback = candidates.hold_mfe - candidates.hold_inc
        take(candidates.loc[giveback.sort_values(ascending=False).index], "large giveback")
    if len(chosen)<6:
        adverse = candidates[candidates.close_inc < 0].sort_values("close_inc")
        take(adverse,"below original take mark")
    if len(chosen)<6:
        take(candidates[candidates.lag_min.gt(0)], "additional eligible update")
    rows = [(eid, lag, reason) for eid,(lag,reason) in chosen.items()]
    selection = pd.DataFrame(rows, columns=KEY+["selection_reason"])
    resolved = selection.merge(frame, on=KEY, validate="one_to_one").sort_values(
        ["checkpoint_ns","episode_id"]).reset_index(drop=True)
    resolved.insert(0, "case_id", [f"c{i+1:02d}" for i in range(len(resolved))])
    return resolved


def style(ax):
    ax.spines[["right","top"]].set_visible(False)
    ax.tick_params(labelsize=9, length=3, color="#748794")
    ax.grid(axis="y", color="#dbe2e6", lw=.7)
    ax.ticklabel_format(axis="y", useOffset=False, style="plain")


def market(row, last, first):
    s = pd.read_parquet(CACHE / row.date / "seconds.parquet",
                        filters=[("t",">=",int(first)),("t","<=",int(last))])
    tp_ix = s.t.searchsorted(row.tp_ns, side="right")-1
    if tp_ix<0:
        raise ValueError("No chart support before TP")
    seg = int(s.seg.iat[tp_ix])
    valid = (s.seg==seg) & (s.seg>=0)
    for col in ["bid","ask","vw60","vw300","vw1800"]:
        s.loc[~valid,col] = np.nan
    s["mid"] = (s.bid+s.ask)/2
    s["minute"] = (s.t-row.tp_ns)/MIN
    return s,seg


def bands(ax,r,show_labels=False):
    # All references are known at reviewed decision but C is specifically frozen at TP.
    af = ax.get_xlim()
    ax.axhspan(r.b_center-.5,r.b_center+.5,color=GREEN,alpha=.12)
    ax.hlines(r.c_center-.5*r.side, max(0.,af[0]),af[1],color=BLUE,lw=1.25,ls="--",
              label="Ближняя граница C" if show_labels else None)
    ax.hlines(r.return_px, max(0.,af[0]),af[1],color=RED,lw=1.1,ls=":",
              label="Возврат за B" if show_labels else None)
    ax.set_xlim(*af)


def prices(ax, s):
    ax.plot(s.minute,s.mid,color=INK,lw=1,label="Mid")
    ax.plot(s.minute,s.vw60,color=GREEN,lw=1.05,label="VWAP 1 мин")
    ax.plot(s.minute,s.vw300,color=ORANGE,lw=1.05,label="VWAP 5 мин")
    ax.plot(s.minute,s.vw1800,color="#8165a0",lw=1,label="VWAP 30 мин")


def entries(ax,r,left,right):
    xentry = (r.entry_ns-r.tp_ns)/MIN
    if left<=xentry<=right:
        ax.scatter([xentry],[r.entry_px],marker="^" if r.side==1 else "v",
                   color=BLUE,s=48,zorder=5,label="Исходный вход")
    ax.scatter([0],[r.tp_px],marker="D",c=ORANGE,s=38,zorder=6,label="Старый тейк")
    ax.axvline(0,color=ORANGE,lw=.85,alpha=.8)


def renko(ax,r,seg,left,right):
    b = pd.read_parquet(CACHE / r.date / "bricks.parquet",
                        filters=[("t","<=",int(r.checkpoint_ns)),("seg","=",seg)])
    grid = np.linspace(left,right,700)
    times = (grid*MIN+r.tp_ns).astype("int64")
    states = np.zeros((4,len(times)))
    for j,scale in enumerate((50,100,200,500)):
        sub = b[b.sc.eq(scale)]
        ix = sub.t.searchsorted(times, side="right")-1
        good = ix>=0
        states[j,good] = sub.di.to_numpy()[ix[good]]
    cmap = ListedColormap(["#ba6880","#e5e9eb","#50968b"])
    ax.imshow(states,extent=(left,right,3.5,-.5),vmin=-1,vmax=1,aspect="auto",
              interpolation="nearest",cmap=cmap)
    ax.set_yticks([0,1,2,3],["Re50","Re100","Re200","Re500"])
    ax.set_title("Последнее опубликованное направление на каждом масштабе",loc="left",fontsize=10)
    ax.tick_params(axis="both",length=0,labelsize=8)
    ax.spines[:].set_visible(False)
    ax.axvline(0,color=ORANGE,lw=1)
    ax.set_xlabel("Минуты относительно первого тейка")


def native_quote(r):
    meta = json.loads((CACHE.parent / "sources.json").read_text(encoding="utf-8"))
    src = next(d for d in meta if d["date"]==r.date)
    tape = load_native(ROOT/"market"/src["key"]/"quotes.parquet",
                       int(r.checkpoint_ns-16*NS),int(r.checkpoint_ns))
    if tape.group[-1]<0 or r.checkpoint_ns-tape.t[-1]>15*NS:
        return np.nan,np.nan
    return tape.bid[-1]/NS,tape.ask[-1]/NS


def prefix(r,dest):
    lag = int(r.lag_min)
    left = max(-90.,min(-25.,(r.entry_ns-r.tp_ns)/MIN-2))
    s,seg = market(r,r.checkpoint_ns,r.tp_ns+left*MIN)
    bid,ask = native_quote(r)
    fig = plt.figure(figsize=(10,7.75),layout="constrained")
    gs = fig.add_gridspec(3,1,height_ratios=(2.9,1.95,.82))
    ax,zoom,rk = [fig.add_subplot(gs[i]) for i in range(3)]
    side = "LONG" if r.side==1 else "SHORT"
    fig.suptitle(f"{r.case_id.upper()}     {r.date}     {side}     •     {utc(r.checkpoint_ns,True)} UTC",
                 fontsize=15,color=INK,weight="bold",ha="left",x=.08)
    ax.set_title(f"B {r.b_center:.2f} ±0.50     C, край {r.c_center-.5*r.side:.2f}     "
                 f"Возврат {r.return_px:.2f}     Структурный R {r.risk:.2f} USD/oz\n"
                 f"История B к решению    •    пробоев {number(r.x_b_break_n,0)}    "
                 f"отбоев {number(r.x_b_reject_n,0)}    возраст {number(r.x_b_age_min,0)} мин",
                 loc="left",fontsize=10)
    prices(ax,s)
    right = float(lag) if lag else .02
    ax.set_xlim(left,right)
    bands(ax,r,True)
    entries(ax,r,left,right)
    ax.set_ylabel("GC · USD/oz")
    ax.legend(loc="best",ncols=4,fontsize=8,framealpha=.92)
    style(ax)
    lo = max(left,lag-7)
    z = s[s.minute>=lo]
    prices(zoom,z)
    zoom.fill_between(z.minute,z.bid,z.ask,color=INK,alpha=.12)
    zoom.axhspan(r.b_center-.5,r.b_center+.5,color=GREEN,alpha=.12)
    zoom.set_xlim(lo,right)
    zoom.set_ylabel("GC · USD/oz")
    zoom.scatter([lag],[(bid+ask)/2],s=28,c=INK,zorder=7)
    zoom.set_title(f"Последние 7 минут     •     bid {bid:.2f}   ask {ask:.2f}   спред {ask-bid:.2f}\n"
                   f"Последняя минута     •     {r.x_near60:.0%} времени в пределах $1 от B    "
                   f"чистое смещение / длина пути {r.x_eff60:.2f}",
                   loc="left",fontsize=10)
    style(zoom)
    renko(rk,r,seg,left,right)
    fig.text(.08,-.025,"Зелёный — последний кирпич вверх, розовый — вниз, серый — нет публикации. "
             "Цены на графике — секундный срез. Вход и тейк — нативные исполнения.",
             fontsize=8,color=INK)
    fig.savefig(dest,dpi=128,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    return dict(case_id=r.case_id,date=r.date,side=side,decision_ns=int(r.checkpoint_ns),
                decision_second=int((r.checkpoint_ns//NS)%86400),lag_min=lag,
                entry_ns=int(r.entry_ns),entry_px=float(r.entry_px),tp_ns=int(r.tp_ns),
                tp_px=float(r.tp_px),risk=float(r.risk),bid=bid,ask=ask,
                prefix_path=dest.resolve().as_posix())


def export_prefix():
    frame = joined()
    selected = select(frame)
    (REVIEW/"prefix").mkdir(parents=True,exist_ok=True)
    (REVIEW/"outcome").mkdir(parents=True,exist_ok=True)
    public = [prefix(r,REVIEW/"prefix"/f"{r.case_id}.png") for r in selected.itertuples()]
    (REVIEW/"prefix_cases.json").write_text(json.dumps(dict(cases=public),indent=2),encoding="utf-8")
    selected[["case_id",*KEY,"selection_reason"]].to_csv(REVIEW/"outcome"/"selection.csv",index=False)
    print("prefix_cases",len(public))


OUTCOME_NAMES = {"CONTINUE":"Цена достигла C", "RETURN":"Цена вернулась за B",
                 "TIMEOUT":"Без подтверждения до срока", "UNKNOWN":"Неполное наблюдение"}
ACTIONS = {"close":"закрытие", "hold":"удержание", "reverse":"разворот",
           "one_lot_close":"только закрытие", "legacy_close":"старый тейк"}


def outcomes(r, predictions, policies, dest):
    s,seg = market(r,min(r.deadline_ns,r.support_end_ns),r.tp_ns-12*MIN)
    preds = predictions[(predictions.episode_id==r.episode_id)&(predictions.model=="critic")]
    preds = preds.sort_values("checkpoint_ns")
    policy_rows = policies[policies.origin_id.eq(r.origin_id)].set_index("policy")
    current = policy_rows.loc["critic_close"]
    counter = policy_rows.loc["critic_reverse"]
    seq = preds[preds.checkpoint_ns==r.checkpoint_ns]
    if len(seq)!=1:
        raise ValueError(f"Missing model output for {r.case_id}")
    horizon = (r.deadline_ns-r.tp_ns)/MIN
    past = s.minute<=r.lag_min
    fig = plt.figure(figsize=(10,7.8),layout="constrained")
    gs = fig.add_gridspec(3,1,height_ratios=(2.7,1.0,1.0))
    ax,probs,summary = [fig.add_subplot(gs[i]) for i in range(3)]
    side = "LONG" if r.side==1 else "SHORT"
    fig.suptitle(f"{r.case_id.upper()}     {r.date}     {side}     •     {OUTCOME_NAMES[r.outcome]}",
                 fontsize=15,color=INK,weight="bold",ha="left",x=.07)
    ax.plot(s.loc[past,"minute"],s.loc[past,"mid"],c="#9ca6ae",lw=.8,label="До оценки")
    ax.plot(s.loc[~past,"minute"],s.loc[~past,"mid"],c=INK,lw=.95,label="После оценки")
    ax.plot(s.minute,s.vw300,color=ORANGE,lw=.9,label="VWAP 5 мин")
    ax.set_xlim(-12,horizon)
    bands(ax,r,True)
    ax.axvline(r.lag_min,color="#696b77",ls="--",lw=1,label="Момент оценки")
    entries(ax,r,-12,horizon)
    if r.event_ns>0 and r.outcome in ("CONTINUE","RETURN"):
        threshold = r.c_center-.5*r.side if r.outcome=="CONTINUE" else r.return_px
        ax.scatter([(r.event_ns-r.tp_ns)/MIN],[threshold],marker="*",s=165,c=BLUE,
                   edgecolor="white",lw=.5,zorder=6,label="Подтверждение по mid")
    for ts,px,label,col,marker in ((r.cap_exec_ns,r.cap_exit_px,"Защитный выход",RED,"X"),
                                   (current.fill_ns,current.fill_px,"Выход критика",BLUE,"s")):
        if ts>0 and np.isfinite(px):
            ax.scatter([(ts-r.tp_ns)/MIN],[px],marker=marker,c=col,s=54,label=label,zorder=7)
    support = (r.support_end_ns-r.tp_ns)/MIN
    if r.outcome=="UNKNOWN" and support<horizon-.02:
        ax.axvspan(support,horizon,facecolor="#e6e9eb",alpha=.5,hatch="///",
                   label="Нет непрерывного наблюдения")
    ax.set_ylabel("GC · USD/oz")
    ax.legend(loc="best",ncols=3,fontsize=8)
    ax.set_title(f"Диагностика до 90 мин от первого тейка   •   решение в +{r.lag_min} мин   •   "
                 f"момент исхода {utc(r.event_ns)} UTC",loc="left",fontsize=10)
    style(ax)
    for col,name,color in (("p_continue","C первым",BLUE),("p_return","Возврат за B первым",RED),
                           ("p_neither","Без подтверждения","#7d858c")):
        probs.plot(preds.lag_min,preds[col],marker="o",ms=4,c=color,lw=1,label=name)
        probs.scatter([r.lag_min],[seq.iloc[0][col]],s=70,facecolors="none",edgecolors=color)
    probs.set_ylim(-.03,1.03)
    probs.set_xlim(-.3,max(5.,float(preds.lag_min.max())+.5))
    probs.set_title("Прогноз при каждом доступном пересмотре до первого исхода",loc="left",fontsize=10)
    probs.legend(loc="best",fontsize=8,ncols=3)
    probs.set_ylabel("Вероятность")
    probs.set_xlabel("Минуты от первого тейка")
    style(probs)
    summary.axis("off")
    line1 = (f"Механическое удержание    {utc(r.cap_exec_ns,True)}  •  "
             f"цена {number(r.cap_exit_px)}  •  прибавка {number(r.hold_inc,2,True)}")
    trig = "защитный ордер" if current.choice=="hold" else f"решение в +{current.act_lag:g} мин"
    line2 = (f"Критик с правом закрытия    {ACTIONS.get(current.choice,current.choice)}, {trig}  •  "
             f"{utc(current.fill_ns,True)}  •  цена {number(current.fill_px)}  •  прибавка "
             f"{number(current.extension,2,True)}")
    line3 = (f"Критик с правом разворота    {ACTIONS.get(counter.choice,counter.choice)}  •  "
             f"прибавка {number(counter.extension,2,True)}")
    line4 = (f"Если исполнить в показанном срезе    закрытие {number(r.close_inc,2,True)}  •  "
             f"заявка на разворот {number(r.reverse_inc,2,True)}  •  доступно {r.reversal_size} на лучшей цене")
    summary.text(0,.97,"Прибавка к старому тейку, USD/oz   •   время исполнения UTC",
                 fontsize=10,weight="semibold",color=INK,va="top")
    summary.text(0,.68,"\n".join((line1,line2,line3,line4)),fontsize=9.2,va="top",linespacing=1.6)
    fig.savefig(dest,dpi=128,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    return {"case_id":r.case_id, "date":r.date,"source_grid":"1s midpoint; Renko native publications",
            "diagnostic_outcome":r.outcome,"event_ns":int(r.event_ns),
            "episode_id":r.episode_id,"checkpoint_ns":int(r.checkpoint_ns),"origin_id":r.origin_id,
            "source_ordinal_ns":{"entry":int(r.entry_ns),"origin":int(r.tp_ns),
                                 "support_end":int(r.support_end_ns),"deadline":int(r.deadline_ns)},
            "parent_side":int(r.side),"currency":"USD/oz",
            "entry_price":float(r.entry_px),"tp_price":float(r.tp_px),"parent_net":float(r.parent_cash),
            "C_edge":float(r.c_center-.5*r.side),"return_price":float(r.return_px),
            "stagnation_now":bool(r.friction),"selection_reason":r.selection_reason,
            "same_checkpoint_native":{k:getattr(r,k) for k in
                ("decision_fill_ns","decision_price","reversal_size","close_inc","fresh_pnl",
                 "reverse_open","reverse_inc","reverse_kind","reverse_exit_ns","reverse_exit_px",
                 "hold_inc","cap_kind","cap_trigger_ns","cap_exec_ns","cap_exit_px")},
            "predictions":preds[["lag_min","checkpoint_ns","p_continue","p_return","p_neither"]].to_dict("records"),
            "policies":policy_rows.loc[["old_close","hold","clock","snapshot","critic_initial","critic_close",
                                        "critic_reverse","critic_counter"],
                         ["choice","act_lag","fill_ns","fill_px","exit_time","last_px","newleg","extension"]]
                         .reset_index().to_dict("records")}


def export_outcomes():
    selection = pd.read_csv(REVIEW/"outcome"/"selection.csv")
    frame = selection.merge(joined(),on=KEY,validate="one_to_one")
    predictions = pd.read_parquet(OUT/"predictions.parquet")
    policies = pd.read_parquet(OUT/"econ_trades.parquet")
    rows = [outcomes(r,predictions,policies,REVIEW/"outcome"/f"{r.case_id}.png")
            for r in frame.itertuples()]
    clean = json.loads(pd.Series(rows).to_json(orient="values",double_precision=14))
    (REVIEW/"outcome"/"receipts.json").write_text(json.dumps(clean,ensure_ascii=False,indent=2),
                                                 encoding="utf-8")
    print("revealed_cases",len(rows))


def overview():
    episodes = pd.read_parquet(OUT/"episodes.parquet").query("split=='test' and selected")
    cp = pd.read_parquet(OUT/"checkpoints.parquet").query("split=='test' and selected and lag_min==1")
    stage2 = pd.read_parquet(OUT/"second_stage.parquet").query("split=='test' and selected")
    paired = pd.read_csv(OUT/"econ_paired.csv").query("control=='hold'")
    fig = plt.figure(figsize=(10.6,7.8),layout="constrained")
    gs = fig.add_gridspec(2,2,height_ratios=(1.2,1))
    ax = fig.add_subplot(gs[0,:])
    fig.suptitle("GC после первого тейка    •    июнь – 1 сентября 2026",fontsize=16,
                 x=.1,ha="left",weight="bold",color=INK)
    for kind,name,color in (("RETURN","Возврат за B",RED),("CONTINUE","Достижение C",BLUE)):
        d = episodes[episodes.outcome.eq(kind)]
        when = np.sort((d.event_ns-d.origin_ns)/MIN)
        ax.step(np.r_[0,when,90],np.r_[0,np.arange(1,len(d)+1),len(d)],where="post",
                color=color,label=f"{name} ({len(d)})",lw=2)
    ticks = [0,1,3,5,10,20,30,60,90]
    ax.set_xscale("function",functions=(np.log1p,np.expm1))
    ax.set_xticks(ticks,[str(t) for t in ticks])
    ax.set_xlim(0,90)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left",frameon=False)
    ax.set_ylabel("Число эпизодов")
    ax.set_xlabel("Минуты от первого тейка")
    ax.set_title(f"Первое подтверждённое событие на {len(episodes)} пригодных тейках",loc="left",fontsize=11)
    style(ax)
    st = fig.add_subplot(gs[1,0])
    labels, parts = [],[]
    for friction,label in ((0,"Без стагнации"),(1,"В стагнации")):
        d = cp[cp.friction.eq(friction)]
        labels.append(f"{label}, n={len(d)}")
        parts.append([sum(d.outcome==v) for v in ["CONTINUE","RETURN"]])
    for i,counts in enumerate(parts):
        n = sum(counts)
        start = 0
        for count,color in zip(counts,[BLUE,RED]):
            width = count/n
            st.barh(i,width,left=start,height=.48,color=color)
            st.text(start+width/2,i,str(count),va="center",ha="center",color="white",weight="bold")
            start += width
    st.set_xlim(0,1)
    st.set_ylim(1.65,-.7)
    st.set_yticks([0,1],labels)
    st.set_xticks([0,.5,1],["0%","50%","100%"])
    st.spines[["top","right","left"]].set_visible(False)
    st.set_title("Состояние через 1 минуту\nи первый исход оставшихся эпизодов",loc="left",fontsize=10)
    count2 = stage2[stage2.primary90.eq("RETURN")].second.value_counts()
    st.set_xlabel(f"После первого возврата за B ({count2.sum()})\n"
                  f"{count2.get('EXTEND_AGAINST',0)} продолжили коррекцию на 1R, "
                  f"{count2.get('RECLAIM_B',0)} вернулись через B.",fontsize=9,ha="center")
    act = fig.add_subplot(gs[1,1])
    rules = [("critic_close","Закрытие"),("critic_reverse","Разворот"),("critic_counter","Против Re200/500")]
    for phase,offset,color,title in (("cal",-.1,"#8d947e","Апрель–май"),
                                     ("test",.1,BLUE,"Июнь–1 сентября")):
        v = paired[paired.split.eq(phase)].set_index("policy").loc[[name for name,_ in rules]]
        y = np.arange(len(rules))+offset
        act.hlines(y,v.ci_lo,v.ci_hi,color=color,lw=2)
        act.scatter(v["mean"],y,c=color,s=35,label=title,zorder=3)
    act.axvline(0,color=INK,lw=.8)
    act.set_yticks(np.arange(len(rules)),[name for _,name in rules])
    act.invert_yaxis()
    act.spines[["top","right","left"]].set_visible(False)
    act.legend(loc="lower left",bbox_to_anchor=(0,-.38),ncol=2,fontsize=8,frameon=False)
    act.set_title("Прибавка к защищённому удержанию\nсреднее на сопоставимый сигнал счёта, 95% по дням",
                  loc="left",fontsize=10)
    act.set_xlabel("USD/oz")
    fig.savefig(OUT/"overview.png",dpi=135,bbox_inches="tight",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["prefix","outcome","overview"],required=True)
    args = parser.parse_args()
    if args.stage=="prefix":
        export_prefix()
    elif args.stage=="outcome":
        export_outcomes()
    else:
        overview()
