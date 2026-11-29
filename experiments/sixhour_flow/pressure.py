"""Separate heavy aggressive effort with little price response from effective aggressive flow."""
import numpy as np
import pandas as pd
from .features import OUT,NS
from .event_models import read
from .micro_labels import MICRO
from .models import TRAIN_END,partition
from .event_eval import scored,expand,hash_coin
from .attribution import interval


def gates(f,w,adaptive):
    flow=f[f"w{w}_signed"].to_numpy()
    vol=f[f"w{w}_prints"].to_numpy()
    magnitude=np.abs(flow)
    # Response to the observed dominant aggressor in units of the recent minute range.
    response=np.sign(flow)*f[f"w{w}_net"].to_numpy()/f.unit.to_numpy()
    dates=f.date.to_numpy();phase=f.phase.to_numpy()
    date_list=np.unique(dates)
    eligible=np.zeros(len(f),bool);category=np.full(len(f),"other",dtype="U8")
    for j,day in enumerate(date_list):
        if day<TRAIN_END: continue
        ref=(dates<day)&(dates>=date_list[max(0,j-40)]) if adaptive else dates<TRAIN_END
        for ph in ("London","Overlap","NY"):
            zone=(phase==ph)&np.isfinite(response)&(flow!=0)
            prev=ref&zone
            if prev.sum()<100: continue
            enough=np.quantile(vol[prev],.333)
            pressure=np.quantile(magnitude[prev],.667)
            large=zone&(vol>=enough)&(magnitude>=pressure)
            sample=response[large&ref]
            if len(sample)<60:continue
            lo,hi=np.quantile(sample,[1/3,2/3])
            now=large&(dates==day)
            eligible[now]=True
            category[now&(response<=lo)]="stall"
            category[now&(response>hi)]="through"
    return category,eligible,np.sign(flow)


def run():
    f=read()
    numeric_time={d:pd.Timestamp(d+" 16:00",tz="Europe/London").value for d in f.date.unique()}
    f["phase"]=np.where(f.nyhour<8+1/3,"London",np.where(f.decision_ns<f.date.map(numeric_time),"Overlap","NY"))
    f["split"]=f.date.map(partition)
    f["week"]=pd.to_datetime(f.date).dt.to_period("W").astype(str)
    m=pd.concat([pd.read_parquet(p,columns=["uid","t5_first05","t30_first05","t30_dmid","t120_dmid",
                                           "t5_with","t5_against","t30_with","t30_against"]) for p in sorted(MICRO.glob("*.parquet"))])
    f=f.merge(m,on="uid",validate="one_to_one")
    test=(f.split!="train").to_numpy()
    d=f[test].reset_index(drop=True);days=sorted(d.date.unique())
    detail=[];account=[];weekly=[]
    for w in (15,60,300):
        for adaptive in (False,True):
            mode="past40" if adaptive else "frozen"
            groups,eligible,sign=gates(f,w,adaptive)
            groups=groups[test];sign=sign[test];eligible=eligible[test]
            aggressor=sign>0
            opposite_book=d.book_now.to_numpy()*sign<0
            near=d.dwell_dist.to_numpy()<=2.5
            for region,mask in (("all",np.ones(len(d),bool)),("near_dwell",near),("opposed_book",opposite_book)):
                for cat in ("stall","through"):
                    use=(groups==cat)&mask
                    for split in ("cal","test","sep"):
                        keep=use&(d.split==split).to_numpy()
                        z=d[keep].copy()
                        flags=aggressor[keep]
                        payoff=np.where(flags,z.y_with_fixed_100_cash,z.y_against_fixed_100_cash)
                        anti=np.where(flags,z.y_against_fixed_100_cash,z.y_with_fixed_100_cash)
                        wdiff=pd.Series(payoff-anti,index=z.index).groupby(z.week).mean()
                        ci=interval(wdiff)
                        secs5=z.t5_first05.to_numpy()*sign[keep]
                        secs30=z.t30_first05.to_numpy()*sign[keep]
                        detail.append(dict(window=w,calibration=mode,region=region,kind=cat,split=split,rows=len(z),
                            same5=np.mean(secs5[np.isfinite(secs5)&(secs5!=0)]==1),
                            same30=np.mean(secs30[np.isfinite(secs30)&(secs30!=0)]==1),
                            move30=np.nanmean(z.t30_dmid*sign[keep]),move120=np.nanmean(z.t120_dmid*sign[keep]),
                            cash5=np.nanmean(np.where(flags,z.t5_with,z.t5_against)),
                            cash30=np.nanmean(np.where(flags,z.t30_with,z.t30_against)),
                            follow=np.nanmean(payoff),fade=np.nanmean(anti),paired_week_difference=wdiff.mean(),
                            paired_lo=ci[0],paired_hi=ci[1]))
            for rule,mask,side in (("fade_stall",groups=="stall",~aggressor),("follow_through",groups=="through",aggressor),
                                  ("mixed",groups!="other",np.where(groups=="stall",~aggressor,aggressor)),
                                  ("near_fade_stall",(groups=="stall")&near,~aggressor),
                                  ("book_fade_stall",(groups=="stall")&opposite_book,~aggressor)):
                for ctl,selected in (("chosen",side),("mirror",~side),("coin",hash_coin(d.decision_ns.to_numpy()))):
                    dd,tr=scored(d,selected,"fixed",100,mask.astype(float),days,lock=True)
                    rr,ww=expand(dd,tr,dict(model=f"w{w}",fit=mode,arm=rule,lat=100,control=ctl))
                    account.extend(rr);weekly.extend(ww)
    pd.DataFrame(detail).to_csv(OUT/"pressure_evidence.csv",index=False)
    pd.DataFrame(account).to_csv(OUT/"pressure_accounts.csv",index=False)
    pd.concat(weekly).to_csv(OUT/"pressure_weeks.csv",index=False)


if __name__=="__main__":
    run()
