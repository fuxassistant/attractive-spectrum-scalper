"""Map native future turnovers, fill opportunity and after-cost cash on the same declared past-state bins."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from .build import sha256,write_json

RATIO=[0,3,6,12,np.inf]
LABEL=["<3","3–6","6–12","≥12"]
LIFE=["0","1","2+"]


def estimate(df,col,seed):
    good=df[["date",col]].dropna()
    if not len(good):return np.nan,np.nan,np.nan,0,0
    d=good.groupby("date")[col].agg(["sum","count"])
    i=np.random.default_rng(seed).integers(0,len(d),(4000,len(d)))
    values=d["sum"].to_numpy()[i].sum(1)/d["count"].to_numpy()[i].sum(1)
    low,hi=np.quantile(values,[.025,.975])
    return good[col].mean(),low,hi,len(good),len(d)


def market(source,targets):
    z=pd.read_parquet(source/"zone_snapshots.parquet")
    z=z[z.scale.eq(360)&~z.tilted&z.date.ge("2025-12-01")&z.date.lt("2026-03-01")].copy()
    t=pd.read_parquet(targets/"prefix_and_path.parquet")
    z=z.merge(t,on=["date","origin","tilted"],validate="one_to_one")
    z["width_spreads"]=1/z.relative_spread
    z["size_bin"]=pd.cut(z.width_spreads, RATIO,labels=LABEL,right=False)
    z["cycles_bin"]=np.select([z.cycles.eq(0),z.cycles.eq(1)],["0","1"],default="2+")
    z["filled"]=z.reference_status.eq(1).astype(float).where(z.reference_status.ne(2))
    z["conditional_net"]=z.reference_net.where(z.reference_status.eq(1))
    return z


def run(source,targets,out):
    out.mkdir(parents=True,exist_ok=False)
    z=market(source,targets);rows=[]
    for (size,cycles),group in z.groupby(["size_bin","cycles_bin"],observed=True):
        row=dict(width_in_spreads=size,visible_cycles=cycles,scheduled=len(group),unknown_net=int(group.reference_status.eq(2).sum()))
        for k in ["future_roundtrip","filled","reference_net","conditional_net","future_in","retrospective"]:
            if k=="future_in":
                group=group.assign(future_in=group.future_inside_fraction)
            if k=="retrospective":
                group=group.assign(retrospective=group.favorable_yes.astype(float))
            point,low,hi,n,d=estimate(group,k,118)
            row.update({k:point,k+"_low":low,k+"_high":hi,k+"_n":n,k+"_dates":d})
        rows.append(row)
    df=pd.DataFrame(rows);df.to_csv(out/"state_price_map.csv",index=False)
    rendered=out/"turns_and_money.png"
    fig,axes=plt.subplots(1,2,figsize=(11.8,5.9))
    fig.patch.set_facecolor("#faf9f5")
    titles=["Будущий полный оборот за 6 минут","Чистый итог фиксированной заявки"]
    series=["future_roundtrip","reference_net"]
    for axis,title,key in zip(axes,titles,series):
        grid=df.pivot(index="visible_cycles",columns="width_in_spreads",values=key).reindex(index=LIFE,columns=LABEL)
        n=df.pivot(index="visible_cycles",columns="width_in_spreads",values=key+"_n").reindex(index=LIFE,columns=LABEL)
        values=grid.to_numpy()
        colors=plt.get_cmap("YlGnBu" if key=="future_roundtrip" else "RdBu").copy()
        colors.set_bad("#deded9")
        params={"vmin":0.,"vmax":max(.30,np.nanmax(values))} if key=="future_roundtrip" else {"norm":TwoSlopeNorm(vmin=min(-.40,np.nanmin(values)),vcenter=0.,vmax=.40)}
        im=axis.imshow(values,aspect="auto",cmap=colors,**params)
        for r in range(3):
            for c in range(4):
                val=values[r,c];num=n.to_numpy()[r,c]
                if not np.isfinite(val):msg="—"
                else:msg=("{:.1f}%".format(100*val) if key=="future_roundtrip" else "{:+.2f}".format(val))+"\nn="+str(int(num))
                color=colors(im.norm(val)) if np.isfinite(val) else (1,1,1,1)
                shade="white" if .2126*color[0]+.7152*color[1]+.0722*color[2]<.51 else "#18272c"
                axis.text(c,r,msg,ha="center",va="center",fontsize=11,color=shade)
        axis.set_xticks(range(4),LABEL);axis.set_yticks(range(3),LIFE)
        axis.set_xlabel("Ширина зоны / текущий спред",labelpad=9)
        axis.set_title(title,fontsize=13,pad=13)
        for spine in axis.spines.values():spine.set_visible(False)
    axes[0].set_ylabel("Полные обороты до решения",labelpad=10)
    fig.suptitle("Жизнь коридора и цена входа на GC",fontsize=20,x=.06,ha="left",y=.98)
    fig.text(.06,.875,"6-минутная горизонтальная зона · декабрь 2025 — февраль 2026 · котировки GC",fontsize=11,color="#405560")
    fig.subplots_adjust(left=.08,right=.985,top=.74,bottom=.23,wspace=.18)
    fig.text(.06,.10,"Число n учитывает только известные исходы соответствующей ячейки. Справа — USD/oz на момент решения,",fontsize=10)
    fig.text(.06,.06,"включая неисполненные заявки. Правило открывается после возврата у ближней стенки. Ячейки не образуют один счёт.",fontsize=10)
    fig.savefig(rendered,dpi=150,facecolor=fig.get_facecolor());plt.close(fig)
    write_json(out/"receipt.json",dict(source=sha256(Path(__file__)),past_state=sha256(source/"receipt.json"),future=sha256(targets/"receipt.json"),
              dates=z.date.nunique(),snapshots=len(z),subgroups="declared 4 width/spread bins x 3 visible cycle counts. Observational, former validation dates, no profitable subset selected.",
              table=sha256(out/"state_price_map.csv"),plot=sha256(rendered)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ["source","targets","out"]:p.add_argument(k,type=Path)
    a=p.parse_args();run(a.source,a.targets,a.out)
