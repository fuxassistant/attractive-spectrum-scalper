"""Check published denominators and render the account and trend comparisons."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .origins import OUT


def main():
    receipt = json.loads((OUT/"origins.json").read_text())
    origins = pd.read_parquet(OUT/"origins.parquet")
    chosen = origins[origins.joint_favorable]
    branches = pd.read_parquet(OUT/"prearmed.parquet")
    assert not branches.duplicated(["origin_id","h","rscale"]).any()
    assert len(branches)==6*len(origins[origins.joint_favorable|origins.cal_joint_favorable])
    np.testing.assert_allclose(branches["add"]-branches.hold,branches.new_same,equal_nan=True)
    assert np.isclose(chosen.parent_cash.sum(),receipt["primary_parent_cash"])
    pre = pd.read_csv(OUT/"prearmed_outcomes.csv")
    p = pre[(pre.h==30)&(pre.rscale==1)&(pre.scope=="paired")].set_index("action")
    assert p.known.nunique()==1 and p.increment["close"]==0
    trends = pd.read_csv(OUT/"confirmed_trend_distribution.csv")
    trends = trends[trends.parent_sign=="gain"].set_index("window")
    assert np.all(trends[["neither","local_only","large","censored"]].sum(axis=1)==len(chosen[chosen.parent_cash>0]))
    rules = pd.read_csv(OUT/"sign_selected.csv")
    names = ["one_hour_reverse_hold","one_hour_reverse_add","one_hour_add_hold","one_hour_add_add"]
    labels = ["Разворот / удержание","Разворот / добавление","Добавление / удержание","Добавление / добавление"]
    fig,ax = plt.subplots(1,2,figsize=(12.6,4.9),width_ratios=(.9,1.1),layout="constrained")
    left,right = ax
    total = np.zeros(2)
    for name,caption,color in (("neither","Без подтверждения","#c9cdcb"),("local_only","Локальный","#76a5bf"),
                               ("large","Старший","#17736a")):
        v = trends.loc[["at_original_close","through_close_plus_60m"],name].to_numpy()
        left.barh([0,1],v,left=total,label=caption,color=color,height=.47)
        for j,n in enumerate(v):
            if n>=5:
                left.text(total[j]+n/2,j,str(n),ha="center",va="center",color="white" if name=="large" else "#14252a")
        total+=v
    left.set_yticks([0,1],["К выходу","Ещё через час"])
    left.invert_yaxis()
    left.set_xlabel("Число исходных прибыльных позиций")
    left.set_title("Тренд от исходного входа · 91 позиция",loc="left",fontsize=11)
    left.legend(frameon=False,fontsize=9,loc="lower left",bbox_to_anchor=(-.03,-.32),ncol=2)
    x = np.arange(len(names))
    for phase,caption,color,off in (("cal","Апрель–май","#8e947f",-.17),("test","Июнь–1 сентября","#326c93",.17)):
        data = rules[rules.phase==phase].set_index("rule").loc[names]
        right.barh(x+off,data.mean_vs_delayed_R,height=.29,label=caption,color=color)
        right.errorbar(data.mean_vs_delayed_R,x+off,
                       xerr=[data.mean_vs_delayed_R-data.ci_lo_R,data.ci_hi_R-data.mean_vs_delayed_R],
                       fmt="none",ecolor="#47525a",lw=.9,capsize=2)
    right.axvline(0,color="#333",lw=.8)
    right.set_yticks(x,labels,fontsize=9)
    right.invert_yaxis()
    right.set_xlabel("Разница с закрытием, R на сопоставимый сигнал")
    right.set_title("Действие после минуса / после плюса · 60 мин",loc="left",fontsize=11)
    right.legend(frameon=False,fontsize=9,loc="lower left",bbox_to_anchor=(0,-.32),ncol=2)
    for a in ax:
        a.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"exit_findings.png",dpi=145)
    plt.close(fig)
    record = dict(selected=receipt["selected"],known=len(chosen),cash=receipt["primary_parent_cash"],
                  native_audit=json.loads((OUT/"independent_audit.json").read_text()),
                  prearmed_pairs_30=int(p.known.iloc[0]),windows=list(trends.index))
    (OUT/"summary.json").write_text(json.dumps(record,indent=2))


if __name__=="__main__":
    main()
