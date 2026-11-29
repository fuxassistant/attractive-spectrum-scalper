import json
import base64
import gzip
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .build import OUT,KEY
from .learn import read


def research_figure(model_dir):
    risk=pd.read_csv(OUT/"risk_to_touch.csv")
    z=risk[(risk.bank=="trend") & (risk.relative==1) & (risk.horizon=="90m") & (risk.part=="sep_late")]
    fig,(left,right)=plt.subplots(1,2,figsize=(10.5,4.2),layout="constrained")
    for color,(_,v) in zip(("#357886","#ba7a2a","#705286"),z.sort_values("target").iterrows()):
        left.plot(range(5),100*v[["r1","r2","r4","r8","rate"]].to_numpy(dtype=float),marker="o",
                  color=color,label=f"цель +{v.target:.0f}")
    left.set(xlabel="допустимая просадка до первого касания, USD/oz",ylabel="доля всех входов, %",ylim=(0,100))
    left.set_xticks(range(5),["1","2","4","8","без стопа"])
    left.set_title("Потенциал первоначальной стороны",loc="left",fontsize=11)
    left.legend(fontsize=8);left.grid(axis="y",alpha=.18)
    daily=pd.read_csv(model_dir/"daily.csv")
    for name,color,label in (("full","#216778","модель"),("mechanic_at_requests","#a47937","механика в допуски модели"),
                             ("opposite_at_requests","#7e6395","зеркало в те же допуски")):
        g=daily[(daily.part=="sep_late") & (daily.arm=="trail4") & (daily.policy==name)]
        right.plot(range(6),np.r_[0,g.net_known.cumsum()],color=color,marker="o",label=label)
    right.axhline(0,color="#444",lw=.7)
    right.set_xticks(range(6),["старт","21","22","23","24","25"])
    right.set(xlabel="сентябрь 2026",ylabel="результат счёта, USD/oz")
    right.set_title("Одна позиция, выход с отставанием 2",loc="left",fontsize=11)
    right.legend(fontsize=8);right.grid(axis="y",alpha=.18)
    fig.suptitle("GC  •  21–25 сентября",fontsize=14)
    fig.savefig(OUT/"risk_and_account.png",dpi=145);plt.close(fig)


def main():
    model_dir=OUT/"venue_model"
    f=pd.read_parquet(model_dir/"decisions.parquet")
    p=pd.read_parquet(OUT/"opening_profiles.parquet")
    live=pd.read_parquet(model_dir/"ledger.parquet").query("policy=='full' and arm=='trail4'")[KEY].assign(live=True)
    f=f.merge(live,on=KEY,how="left",validate="one_to_one")
    a=read("arms")
    for n in ("trail4","renko4"):
        f=f.merge(a[a.arm.eq(n)][KEY+["cash"]].rename(columns={"cash":n}),on=KEY)
    z=p[p.horizon.eq("90m")][KEY+["outcome","mfe","mae","pre8_risk","minutes8"]]
    f=f.merge(z,on=KEY)
    for name in ("ahead","back"):
        f[name+"_hz"]=np.expm1(f[name+"_pre30_rate"])
    cal=pd.read_parquet(OUT/"calendar_horizons.parquet")[KEY+["next_clock","hit8_ns","status"]].rename(
        columns={"next_clock":"venue_clock","hit8_ns":"clock_hit8","status":"clock_status"})
    f=f.merge(cal,on=KEY,validate="one_to_one")
    f["utc"]=pd.to_datetime(f.signal_ns,utc=True).dt.strftime("%H:%M:%S.%f").str[:-3]
    f["execution"]=np.select([~f.relative.eq(f.best_full),~f.request_full,
                              f.part.isin(["fit","july"]),f.live.eq(True)],
                             ["другая сторона","WAIT","разрешено","сделка"],default="занят счёт")
    early=read("oracle")
    early=early[early.horizon.str.startswith("r")]
    early["compact"]=list(zip(early.horizon,early.status,early.seconds.div(60).round(2),early.bodies,
                               early.mfe,early.mae,early["last"]))
    bodies=early.groupby(KEY).compact.agg(list).rename("bricks")
    f=f.merge(bodies,on=KEY,validate="one_to_one")
    fields=["day","utc","bank","id","side","relative","best_full","execution","story","p_full","ev_full",
            "mid","spread","trend180","vw5","prev_vwap","ahead_px","ahead_src","ahead_hz","ahead_pre30_visits",
            "back_px","back_src","back_hz","back_pre30_visits","next_clock","venue_clock","clock_hit8",
            "clock_status","outcome","mfe","mae","minutes8","pre8_risk","trail4","renko4","bricks"]
    for kind in ("side","value"):
        for j in range(1,4):fields += [f"{kind}_driver{j}",f"{kind}_effect{j}"]
    # Compact row arrays keep the offline file usable without a separate local server.
    raw=f[fields].to_json(orient="values",double_precision=4,force_ascii=False).encode("utf8")
    payload=base64.b64encode(gzip.compress(raw,compresslevel=5,mtime=0)).decode("ascii")
    html=Path(__file__).with_name("atlas_template.html").read_text(encoding="utf8")
    html=html.replace("__KEYS__",json.dumps(fields)).replace("__ROWS__",payload)
    (OUT/"atlas.html").write_text(html,encoding="utf8")
    research_figure(model_dir)


if __name__=="__main__":
    main()
