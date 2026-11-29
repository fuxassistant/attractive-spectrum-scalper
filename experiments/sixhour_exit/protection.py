"""Quantify the difference between a protection threshold and its actually executable fill."""
import numpy as np
import pandas as pd
from .paths import OUT,BASE
from .scores import choose,account


def run():
    f=pd.concat([pd.read_parquet(OUT/'paths.parquet'),pd.read_parquet(OUT/'forward/paths.parquet')],ignore_index=True)
    cut=pd.read_parquet(BASE/'predictions.parquet').query("model=='geometry' and split=='train'").prob.quantile(.25)
    scores=[];extremes=[]
    for (split,cap),g in f[f.prob.ge(cut)].groupby(['split','cap']):
        led=account(choose(g,np.full(len(g),'close')));z=led[led.contact.ge(0)&led.gain.gt(0)&led.distance.notna()].copy()
        floor=np.maximum(.5*z.gain,z.gain-z.gap)
        for a in ('next','trail'):
            known=z[a].notna();slip=(floor-z[a]).clip(lower=0)
            ints=z.loc[known].copy();ints['floor']=floor[known];ints['shortfall']=slip[known];ints['arm']=a;ints['realized']=ints[a]
            extremes.append(ints.nlargest(3,'shortfall')[['id','day','split','cap','signal','contact','arm','floor','realized','shortfall']])
            scores.append(dict(split=split,cap=cap,arm=a,n=int(known.sum()),unknown=int((~known).sum()),
                at_or_above_the_initial_protection=int((z[a]>=floor-1e-8).sum()),slipped_0_5=int((slip>=.5-1e-8).sum()),
                slipped_1=int((slip>=1-1e-8).sum()),max_shortfall=slip.max(),closed_negative=int(z[a].lt(-1e-8).sum()),
                min_profit=z[a].min(),q05=z[a].quantile(.05),median_profit=z[a].median(),best=z[a].max()))
    pd.DataFrame(scores).to_csv(OUT/'protection_fills.csv',index=False)
    pd.concat(extremes).to_csv(OUT/'protection_extremes.csv',index=False)


if __name__=='__main__':run()
