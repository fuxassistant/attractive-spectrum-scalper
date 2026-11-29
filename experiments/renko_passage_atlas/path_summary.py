"""Describe both sides' clocks and what remains unresolved at each horizon."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"research_results/renko_passage_atlas"
META = ROOT/"research_results/gc_weekly_sequence_20261124/data/meta.parquet"
MIN = 60_000_000_000
SIDES = ["long","short"]
LEVELS = [2,4,8,12]
HORIZONS = [5,15,30]


def describe(data):
    rows,clock_rows = [],[]
    for v in LEVELS:
        for h in HORIZONS:
            a,b=(data[f"{side}_state{v}_{h}"] for side in SIDES)
            fully=a.ne("UNKNOWN") & b.ne("UNKNOWN")
            race=data[f"race{v}_{h}"]
            row=dict(level=v,minutes=h,proposals=len(data),both=int((a.eq("HIT")&b.eq("HIT")).sum()),
                     long_only=int((a.eq("HIT")&b.eq("MISS")).sum()),
                     short_only=int((a.eq("MISS")&b.eq("HIT")).sum()),
                     neither=int(race.eq("NONE").sum()),partial=int((~fully).sum()),
                     first_long=int(race.eq("LONG").sum()),first_short=int(race.eq("SHORT").sum()),
                     first_tie=int(race.eq("TIE").sum()),first_unknown=int(race.eq("UNKNOWN").sum()))
            assert sum(row[k] for k in ["both","long_only","short_only","neither","partial"])==len(data)
            assert sum(row[k] for k in ["first_long","first_short","first_tie","neither","first_unknown"])==len(data)
            rows.append(row)
            for side in SIDES:
                hit=data[f"{side}_state{v}_{h}"].eq("HIT")
                times=(data.loc[hit,f"{side}_hit{v}_ns"]-data.loc[hit,"entry_ns"])/MIN
                mae=data.loc[hit,f"{side}_mae{v}"]
                unknown=data[f"{side}_state{v}_{h}"].eq("UNKNOWN")
                clock_rows.append(dict(side=side,level=v,minutes=h,n=len(data),observed_hits=int(hit.sum()),
                           undetermined=int(unknown.sum()),hit_fraction_lower=hit.mean(),
                           hit_fraction_upper=(hit|unknown).mean(),minutes_p25=times.quantile(.25),
                           minutes_p50=times.quantile(.50),minutes_p75=times.quantile(.75),
                           mae_p50=mae.median(),mae_p90=mae.quantile(.9),
                           hits_with_prior_stop4=int(mae.ge(4).sum())))
    return pd.DataFrame(rows),pd.DataFrame(clock_rows)


def draw(sums, clocks):
    fig,axes=plt.subplots(1,2,figsize=(12,5),gridspec_kw={"width_ratios":[1.65,1]})
    ax, risk=axes
    chosen=sums[sums.level.isin([4,8,12])].reset_index(drop=True)
    pos=np.arange(len(chosen))+np.repeat(np.arange(3)*.45,3)
    left=np.zeros(len(chosen))
    groups=[("long_only","Только лонг","#007680"),("short_only","Только шорт","#b35540"),
            ("both","Обе стороны","#677caa"),("neither","Ни одна","#d8d2c6"),("partial","Неполная пара","#787878")]
    for key,name,color in groups:
        pct=100*chosen[key]/chosen.proposals
        ax.barh(pos,pct,left=left,height=.74,color=color,label=name)
        left+=pct
    ax.set_yticks(pos,[f"+{r.level}   ·   {r.minutes} мин" for r in chosen.itertuples()])
    ax.invert_yaxis()
    ax.set_xlabel("Доля всех проверочных открытий, %")
    ax.set_xlim(0,100)
    ax.legend(ncol=3,loc="upper center",bbox_to_anchor=(.48,-.16),fontsize=8,frameon=False)
    ax.set_title("Какие стороны успели достичь цели",loc="left",fontsize=13)
    c=clocks.query("minutes==15 and level in [4,8,12]")
    for side,label,color,marker in [("long","Лонг","#007680","o"),("short","Шорт","#b35540","s")]:
        g=c[c.side==side]
        risk.plot(g.level,100*g.hits_with_prior_stop4/g.observed_hits,marker=marker,color=color,label=label)
    risk.set_xlabel("Цель, USD/oz")
    risk.set_ylabel("Доля среди достигших цели за 15 минут, %")
    risk.set_xticks([4,8,12])
    risk.set_title("До цели уже достигался убыток −4",loc="left",fontsize=13)
    risk.legend(frameon=False)
    for a in axes:
        a.spines[["top","right"]].set_visible(False)
        a.grid(axis="x" if a==ax else "y",alpha=.16)
        a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT/"passage_distribution.png",dpi=150,bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    paths=pd.read_parquet(OUT/"paths.parquet")
    meta=pd.read_parquet(META,columns=["origin_id","fold_id"])
    data=meta.merge(paths,on="origin_id",validate="one_to_one")
    oot=data[data.fold_id>=0]
    assert len(data)==48203 and len(oot)==44200
    sums,clocks=describe(oot)
    sums.to_csv(OUT/"path_categories.csv",index=False)
    clocks.to_csv(OUT/"path_clocks.csv",index=False)
    draw(sums,clocks)
    print(sums.query("level==8 and minutes==15").to_string(index=False))
    print(clocks.query("level==8 and minutes==15").round(3).to_string(index=False))
