"""Test what the external P(break) changes with event target, optimizer and inputs held equal."""
from pathlib import Path
import numpy as np
import pandas as pd
from assess import data,evaluate

HERE=Path(__file__).resolve().parent


def main():
    g=data()
    g=g[g.one].copy()
    out=[]
    for arch in ["lstm","ssd"]:
        for teacher,with_name,without_name in [("15m","break","no_break"),("10/30/60s","fast","fast_no_feature")]:
            a,b=[HERE/"trained"/(arch+"_"+suffix)/"predictions.parquet" for suffix in [with_name,without_name]]
            if not(a.exists() and b.exists()):continue
            q=g.copy()
            for tag,name in [("with",a),("without",b)]:
                p=pd.read_parquet(name,columns=["origin_id","p_follow","p_break"])
                q=q.merge(p.rename(columns={"p_follow":"side_"+tag,"p_break":"break_"+tag}),
                          on="origin_id",validate="one_to_one")
            y=q.y_dir
            for tag in ["with","without"]:
                s=q["side_"+tag]
                q["ll_"+tag]=np.where(y.notna(),-np.log(np.where(y>0,s,1-s).clip(1e-7,1)),np.nan)
                q["cash_"+tag]=np.where(s>=.5,q.follow,q.opp)
            signed=q.side_with.ge(.5).ne(q.side_without.ge(.5))
            weekly=q.groupby("fold_id").agg(dl1=("ll_with","mean"),dl0=("ll_without","mean"),
                                          cash1=("cash_with","sum"),cash0=("cash_without","sum"))
            gain=weekly.dl0-weekly.dl1
            money=weekly.cash1-weekly.cash0
            lo,hi=evaluate.ci(gain);ml,mh=evaluate.ci(money)
            out.append(dict(arch=arch,teacher=teacher,slots=len(q),changed=signed.sum(),changed_rate=signed.mean(),
                mean_probability_change=(q.side_with-q.side_without).abs().mean(),weekly_ll_reduction=gain.mean(),
                lo=lo/len(gain),hi=hi/len(gain),money_change=money.sum(),money_lo=ml,money_hi=mh))
    pd.DataFrame(out).to_csv(HERE/"paired.csv",index=False)


if __name__=="__main__":main()
