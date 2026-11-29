"""Native spread-move rates by half-dollar price and 30 seconds, with actual time spent."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from .build import OUT,tape
from .levels import schedule
from .paths import NS


def panel(ax,day,stamp,start_m,end_m,levels):
    _,t,b,a,seg=tape(day)
    low,high=stamp+start_m*60*NS,stamp+end_m*60*NS
    l=max(t.searchsorted(low,"right")-1,0);h=min(t.searchsorted(high,"right")+1,len(t))
    t,b,a,seg=[v[l:h] for v in (t,b,a,seg)]
    left,right=np.maximum(t[:-1],low),np.minimum(t[1:],high)
    valid=(right>left)&(seg[:-1]>=0)&(seg[1:]==seg[:-1])
    band=(b[:-1]+a[:-1]+5)//10
    minimum,maximum=band[valid].min(),band[valid].max()
    ntime=(end_m-start_m)*2
    dims=(maximum-minimum+1,ntime)
    dwell=np.zeros(dims);swaps=np.zeros(dims)
    spread=a-b
    for i in np.flatnonzero(valid):
        y=band[i]-minimum
        tick=left[i]
        while tick<right[i]:
            j=int((tick-low)//(30*NS));cut=min(right[i],low+(j+1)*30*NS)
            dwell[y,j]+=(cut-tick)/NS;tick=cut
        if t[i+1]<=high and spread[i+1]!=spread[i]:
            j=min(ntime-1,int((t[i+1]-low)//(30*NS)))
            swaps[y,j]+=1
    rates=np.divide(swaps,dwell,out=np.full(dims,np.nan),where=dwell>=1)
    cmap=plt.colormaps["YlOrBr"].copy();cmap.set_bad("#f4f5f5")
    tile=ax.imshow(rates,origin="lower",aspect="auto",cmap=cmap,norm=Normalize(0,35,clip=True),
                   extent=[start_m,end_m,minimum/2-.25,maximum/2+.25],interpolation="nearest")
    present=(t>=low)&(t<=high)&(seg>=0)
    xx=(t[present]-stamp)/NS/60
    yy=(a[present]+b[present])/20
    s=seg[present]
    yy[np.r_[False,s[1:]!=s[:-1]]]=np.nan
    ax.plot(xx,yy,lw=.6,color="#254b62",alpha=.85)
    for price,pub,label in levels:
        if np.isfinite(price) and pub<=high:
            ax.hlines(price,max(start_m,(pub-stamp)/NS/60),end_m,colors="#683d62",linestyles="--",lw=1)
            ax.text(end_m,price,label,ha="right",va="bottom",fontsize=8,color="#582951")
    ax.axvline(0,color="#303b42",ls=":",lw=1.2)
    ax.set_xlabel("минуты от отмеченного момента");ax.set_ylabel("GC, USD/oz")
    ax.ticklabel_format(useOffset=False,axis="y")
    return tile


def main():
    f=pd.read_parquet(OUT/"venue_model"/"decisions.parquet")
    s=f[(f.day=="2026-09-21")&(f.bank=="range")&(f.id==1885)&(f.side==1)].iloc[0]
    day="2026-09-23";stamp=next(t for t,n in schedule(day) if n=="NYSE")
    c=pd.read_parquet(OUT/"clock_observations.parquet")
    ref=c[(c.day==day)&(c.landmark=="NYSE")&(c.offset_s==0)].iloc[0]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
    panel(ax,s.day,s.signal_ns,-12,0,[(s.back_px,s.back_pub,"POI 4379,50"),(s.ahead_px,s.ahead_pub,"POI 4380,50")])
    tile=panel(bx,day,stamp,-8,8,[(ref.anchor_px,stamp,"цена GC при открытии")])
    ax.set_title("21 сентября · до сигнала 11:02:52 UTC",loc="left",fontsize=11)
    bx.set_title("23 сентября · открытие NYSE 13:30 UTC",loc="left",fontsize=11)
    cb=fig.colorbar(tile,ax=[ax,bx],shrink=.78,pad=.025,extend="max")
    cb.set_label("изменений спреда / секунду в полосе")
    fig.suptitle("Где менялись котировки   ·   полоса 0,50 USD × 30 секунд",fontsize=14)
    fig.savefig(OUT/"activity_before.png",dpi=145);plt.close(fig)


if __name__=="__main__":main()
