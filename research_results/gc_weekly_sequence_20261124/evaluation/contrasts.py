"""Within-week, same-origin paired contrasts with calendar-block uncertainty for all recipes."""
import argparse
import numpy as np
import pandas as pd
from evaluate import ci
from ledger import HERE


def paired(source,key,reference,after,keys):
    old=source[source.variant.eq(reference)]
    new=source[source.variant.eq(after)]
    both=new.merge(old,on=keys,how="inner",validate="one_to_one",suffixes=("_new","_old"))
    both=both[np.isfinite(both[key+"_old"])&np.isfinite(both[key+"_new"])].copy()
    both["delta"]=both[key+"_new"]-both[key+"_old"]
    return both


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--name",required=True)
    parser.add_argument("--base",required=True)
    args=parser.parse_args()
    cash=pd.read_parquet(HERE/(args.name+"_economics.parquet"))
    metric=pd.read_parquet(HERE/(args.name+"_teachers.parquet"))
    cash=cash[cash.week.str.fullmatch(r"\d{4}-\d{2}-\d{2}") & cash.account.eq("common")]
    metric=metric[metric.week.str.fullmatch(r"\d{4}-\d{2}-\d{2}") & metric.account.eq("common")]
    rows=[]
    for model in sorted(set(cash.variant)-{args.base}):
        for df,group,name in [(cash,"rule","net"),(cash,"rule","delta_random"),(metric,"head","auc"),(metric,"head","brier")]:
            g=paired(df,name,args.base,model,["week",group])
            for task,h in g.groupby(group,sort=True):
                h=h.sort_values("week")
                days=pd.to_datetime(h.week).to_numpy("datetime64[D]")
                contiguous=(np.diff(days).astype(int)==7).all()
                economic=df is cash
                aggregate=h.delta.sum() if economic else h.delta.mean()
                lo,hi=ci(h.delta) if contiguous else (np.nan,np.nan)
                if not economic:lo,hi=lo/len(h),hi/len(h)
                rows.append(dict(variant=model,reference=args.base,measure=name,task=task,weeks=len(h),
                          delta=aggregate,ci_lo=lo,ci_hi=hi,weeks_greater=int((h.delta>0).sum()),
                          weeks_less=int((h.delta<0).sum()),median_week_delta=h.delta.median(),
                          better_week_direction="lower" if name=="brier" else "higher"))
    pd.DataFrame(rows).to_csv(HERE/(args.name+"_paired_contrasts.csv"),index=False)
    print(args.name,len(rows),"paired contrasts")


if __name__=="__main__":main()
