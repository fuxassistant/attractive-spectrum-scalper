"""Opening-hour attribution and sensitivity to exceptional wins on an occupied-slot ledger."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/"research_results/frozen_entry_filter"


def concentration(cash):
    values = pd.Series(cash, dtype="float64").dropna()
    wins = values[values > 0].sort_values(ascending=False)
    losses = values[values < 0]
    result = dict(known=len(values), unknown=len(cash)-len(values), wins=len(wins),
                  losses=len(losses), flats=int((values==0).sum()), known_cash=float(values.sum()),
                  gross_win=float(wins.sum()), gross_loss=float(-losses.sum()),
                  median=float(values.median()) if len(values) else None)
    for count in (1,2,3):
        amount = float(wins.head(count).sum())
        result[f"without_best_{count}"] = float(values.sum()-amount)
        result[f"gross_share_best_{count}"] = amount/float(wins.sum()) if len(wins) else None
    return result


def timestamps(frame):
    frame = frame.copy()
    instant = pd.to_datetime(frame.entry_ns, unit="ns", utc=True)
    frame["hour_utc"] = instant.dt.hour
    frame["hour_warsaw"] = instant.dt.tz_convert("Europe/Warsaw").dt.hour
    frame["entry_utc"] = instant
    frame["entry_warsaw"] = instant.dt.tz_convert("Europe/Warsaw")
    return frame


def hour_profile(ledger, policies):
    records = []
    for policy in policies:
        part = ledger[ledger.policy.eq(policy)]
        for hour in range(24):
            sub = part[part.hour_utc.eq(hour)]
            known = sub[sub.cash.notna()]
            hr = sorted(sub.hour_warsaw.unique())
            confirmed=int(sub.entry_known.sum()) if "entry_known" in sub else len(sub)
            records.append(dict(policy=policy,hour_utc=hour,
                observed_warsaw_hours=",".join(str(v) for v in hr),
                slots=len(sub), entries=confirmed, unknown_entry=len(sub)-confirmed,
                known=len(known), unknown=len(sub)-len(known),
                active_dates=sub.date.nunique(), wins=int(known.cash.gt(0).sum()),
                gross_win=known.cash.clip(lower=0).sum(),gross_loss=-known.cash.clip(upper=0).sum(),
                known_cash=known.cash.sum(), mean_known=known.cash.mean(),
                without_best_two=concentration(sub.cash)["without_best_2"]))
    return pd.DataFrame(records)


def grouped(chooser, key, domain):
    agg = chooser.groupby(key).agg(entries=("cash","size"),known=("cash","count"),
                                   known_cash=("cash","sum")).reindex(domain,fill_value=0)
    agg["unknown"] = agg.entries-agg.known
    return agg.reset_index()


def day_sensitivity(source, selected, dest):
    """Leave one common, fully observable date out of both sides of the comparison."""
    table=pd.read_csv(source/"comparisons.csv")
    panel=pd.read_parquet(source/"random_daily.parquet")
    records=[]
    for rule in ["requests","executed","causal"]:
        row=table[(table.control==rule)&(table["sample"]=="filter_random_complete")].iloc[0]
        dates=row.days.split() if isinstance(row.days,str) else []
        simulation=panel.loc[panel.control.eq(rule)].pivot(index="draw",columns="date",values="known_cash")
        for omitted in [None,*dates]:
            keep=[d for d in dates if d!=omitted]
            live=selected[selected.date.isin(keep)]
            observed=float(live.cash.sum())
            assert live.cash.notna().all()
            numbers=simulation[keep].sum(axis=1).to_numpy()
            detail=dict(control=rule,omitted=omitted or "none",n_dates=len(keep),confirmed=len(live),
                        filter_cash=observed, random_mean=float(numbers.mean()),
                        difference=float(observed-numbers.mean()),
                        p_ge=(1+int((numbers>=observed-1e-8).sum()))/(1+len(numbers)))
            records.append(detail)
    pd.DataFrame(records).to_csv(dest/"leave_one_date_out.csv",index=False)


def analyze(ledger, domain, dest, title, random_path=None):
    dest.mkdir(exist_ok=True,parents=True)
    ledger=timestamps(ledger)
    selected=ledger[ledger.policy.eq("filter")].sort_values(["entry_ns","origin_id"])
    policies=["filter","mechanic","mechanic_re5"]
    hours=hour_profile(ledger,policies)
    if random_path is not None and random_path.exists():
        controls=pd.read_csv(random_path).query("control=='executed'")
        hours=hours.merge(controls.drop(columns="control").add_prefix("null_"),
                          left_on="hour_utc",right_on="null_hour_utc",how="left").drop(columns="null_hour_utc")
    hours.to_csv(dest/"hours.csv",index=False)
    selected.to_csv(dest/"filter_trades.csv",index=False)
    days=grouped(selected,"date",pd.Index(domain,name="date"))
    days.to_csv(dest/"days.csv",index=False)
    total=concentration(selected.cash)
    clean=selected[~selected.date.isin(days.loc[days.unknown.gt(0),"date"])]
    totally_observed=concentration(clean.cash)
    totally_observed["dates"]=int(days.unknown.eq(0).sum())
    panels = {"known_trades":total,"fully_observed_filter_dates":totally_observed}
    if random_path is not None and random_path.exists():
        day_sensitivity(random_path.parent,selected,dest)
    groups=[("day",days,"date"),("hour",hours[hours.policy.eq("filter")],"hour_utc")]
    for label,table,key in groups:
        positive=table.loc[table.known_cash.gt(0)].sort_values("known_cash",ascending=False)
        panels[label] = dict(active=int(table.entries.gt(0).sum()),
                            positive=int((table.known_cash.gt(0)&table.unknown.eq(0)).sum()),
                            best_ids=[str(x) for x in positive[key].head(2).tolist()],
                            without_best_one=float(total["known_cash"]-positive.known_cash.head(1).sum()),
                            without_best_two=float(total["known_cash"]-positive.known_cash.head(2).sum()))
    # Every selected exit is attributed to exactly one entry hour. Future prices are never used for rescheduling.
    chk=hours[hours.policy.eq("filter")]
    assert int(chk.slots.sum())==len(selected) and np.isclose(chk.known_cash.sum(),total["known_cash"])
    assert np.isclose(days.known_cash.sum(),total["known_cash"])
    (dest/"summary.json").write_text(json.dumps(panels,indent=2),encoding="utf-8")
    figure(dest, title, chk, days, total)
    return panels


def figure(dest, title, hours, days, summary):
    fig,(daily,curve)=plt.subplots(1,2,figsize=(11,3.9),gridspec_kw={"width_ratios":[1.1,1]})
    x=np.arange(len(days))
    v=days.known_cash.to_numpy()
    daily.bar(x,v,color=np.where(v>=0,"#246f68","#b04f39"),width=.65)
    missing=days.unknown.gt(0)
    if missing.any():
        daily.scatter(x[missing],v[missing],marker="D",s=28,color="#ac7300",label="Есть неизвестный исход")
        daily.legend(frameon=False,fontsize=8,loc="best")
    daily.set_xticks(x,[str(d)[5:] for d in days.date],rotation=35)
    daily.set_title("По торговым датам",loc="left")
    daily.set_ylabel("Сумма известных выплат, USD/oz")
    curve.plot([0,1,2,3],[summary["known_cash"],*[summary[f"without_best_{i}"] for i in (1,2,3)]],
               marker="o",color="#35536d",linewidth=2)
    curve.set_xticks([0,1,2,3])
    curve.set_xlabel("Число исключённых лучших сделок")
    curve.set_title("Те же слоты без лучших сделок",loc="left")
    for ax in (daily,curve):
        ax.axhline(0,color="#788482",lw=.8)
        ax.grid(axis="y",alpha=.18)
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle(title,x=.06,ha="left",fontsize=13)
    fig.tight_layout(rect=[0,0,1,.94])
    fig.savefig(dest/"concentration.png",dpi=150,bbox_inches="tight")
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(9.8,3.5))
    proceeds=hours.known_cash.to_numpy()
    ax.bar(hours.hour_utc, proceeds, color=np.where(proceeds>=0,"#246f68","#b04f39"),width=.65)
    for bar in hours[hours.entries.gt(0)].itertuples():
        ax.annotate(str(bar.entries),(bar.hour_utc,bar.known_cash),textcoords="offset points",
                    xytext=(0,3 if bar.known_cash>=0 else -4),ha="center",
                    va="bottom" if bar.known_cash>=0 else "top",fontsize=8)
    if "null_mean_known_cash" in hours:
        ax.plot(hours.hour_utc,hours.null_mean_known_cash,".",color="#31465b",
                label="Среднее случайного счёта той же частоты")
        ax.legend(loc="best",frameon=False,fontsize=8)
    ax.axhline(0,color="#667573",lw=.8)
    ax.set_xticks(np.arange(0,24))
    ax.set_xlabel("Час входа, UTC. Число у столбца — количество позиций.")
    ax.set_ylabel("Известная сумма, USD/oz")
    ax.set_title(title,loc="left")
    ax.grid(axis="y",alpha=.18)
    ax.set_axisbelow(True)
    ax.spines[["top","right"]].set_visible(False)
    ax.margins(y=.17)
    fig.tight_layout()
    fig.savefig(dest/"hours.png",dpi=150,bbox_inches="tight")
    plt.close(fig)


def main():
    args=argparse.ArgumentParser()
    cohorts=["old_exact","exact","gc_only","control_gc_only"]
    args.add_argument("run",choices=cohorts+[s+"_strict" for s in cohorts])
    run=args.parse_args().run
    source=BASE/"accounts"/run
    title={"old_exact":"Семь ранее изученных сессий · прежний календарь",
           "exact":"Новые сессии · исходный календарь XAU",
           "gc_only":"Новые сессии · календарь только по GC",
           "control_gc_only":"Семь ранее изученных сессий · календарь только по GC"}[run.removesuffix("_strict")]
    title += " · спред от $0,40" if run.endswith("_strict") else " · спред от $0,30"
    ledger=pd.read_parquet(source/"ledger.parquet")
    domain=sorted(pd.read_csv(source/"daily.csv").date.unique())
    result=analyze(ledger,domain,BASE/"profiles"/run,title,source/"random_hours.csv")
    print(run,json.dumps(result,indent=2))


if __name__=="__main__":
    main()
