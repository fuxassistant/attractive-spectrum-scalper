"""Fixed entry-clock illustrations with a separately sealable prefix and native reveal."""
from pathlib import Path
import json
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from build_small import HERE,OLD,STATIC,NS,archive,build_bricks,sources

OUT=HERE/"visual"
GREEN="#11775f"; RED="#a64842"; INK="#253642"; BLUE="#32739e"


def choose(meta,bank):
    g=meta[(meta.fold_id>=0)&meta.scale.isin([.5,1.])].copy()
    for c in ["y_dir","y_reach","cash_follow","cash_invert"]:g[c]=bank[c][g.origin_id]
    g=g[(g.seq_end_ns-g.seq_start_ns>=NS*3)&(g.seq_end_ns-g.seq_start_ns<=180*NS)]
    delta=g.cash_invert-g.cash_follow
    known=g[g.cash_follow.notna()]
    order=[
        ("median_pair",known.assign(k=(delta-delta.median()).abs()).sort_values(["k","origin_id"])),
        ("best_pair",known.assign(k=known.cash_invert-known.cash_follow).sort_values("k",ascending=False)),
        ("worst_pair",known.assign(k=known.cash_invert-known.cash_follow).sort_values("k")),
        ("follow_first_after_losing_exit",g[(g.y_dir==1)&(g.cash_follow<0)&(g.maturity_15_ns>g.exit_ns)].sort_values("origin_id")),
        ("opposing_first_after_profitable_exit",g[(g.y_dir==0)&(g.cash_follow>0)&(g.maturity_15_ns>g.exit_ns)].sort_values("origin_id")),
        ("unknown_support",g[g.cash_follow.isna()].sort_values("origin_id")),
        ("no_material_on_complete_timer",g[g.y_reach.eq(0)].sort_values("origin_id"))]
    picks=[];absent=[]
    for condition,candidate in order:
        candidate=candidate[candidate.cash_follow.notna()] if condition=="median_pair" else candidate
        if picks:
            for _,r in picks:
                candidate=candidate[np.abs(candidate.signal_ns-r.signal_ns)>300*NS]
        if len(candidate):
            picks.append((condition,candidate.iloc[0]))
        else:absent.append(condition)
    # Neutral IDs prevent the reviewer from seeing the criterion represented by a prefix.
    return sorted(picks,key=lambda v: np.random.default_rng(int(v[1].origin_id)+417).random()),absent


def sample(case,cat,sessions):
    rec=cat[case.utc_date][0]
    lo,hi=archive.session_hours.session_bounds_ns(case.date)
    table=pq.read_table(Path(rec["market"])/"quotes.parquet",columns=archive.QCOL,
        filters=[("available_ns",">=",lo),("available_ns","<",hi)],use_threads=False)
    q={k:table[k].to_numpy() for k in archive.QCOL}
    same=np.r_[np.diff(q["available_ns"])!=0,True];q={k:v[same] for k,v in q.items()}
    a,b=next((a,b) for a,b in archive.runs(q) if q["available_ns"][a]==case.segment_start)
    t=q["available_ns"][a:b];bid=q["bid_nano"][a:b]/NS;ask=q["ask_nano"][a:b]/NS
    mid=(q["bid_nano"][a:b]+q["ask_nano"][a:b])//2
    step=round(case.scale*NS);zero=sessions.loc[(case.date,case.symbol),"zero"]
    first=np.flatnonzero((mid-zero)%step==0)[0]
    # Crossing-clock reconstruction needs quote observations only for these visual coordinates.
    no=np.array([],np.int64)
    packets=build_bricks(t[first:],mid[first:],no,no,no,step_nano=step).iloc[:-1]
    clock=packets.end_ns.to_numpy()
    i=clock.searchsorted(case.signal_ns)
    assert clock[i]==case.signal_ns
    hist=packets.iloc[max(0,i-11):i+1]
    assert hist.end_ns.iat[0]==case.seq_start_ns
    return t,bid,ask,mid/NS,hist


def draw(case_id,r,seq,x,obs,category):
    t,bid,ask,mid,pack=obs
    at=int(r.signal_ns);signal_index=t.searchsorted(at)
    zero=mid[signal_index];step=r.scale
    side="LONG" if r.side==1 else "SHORT"
    palette=[GREEN if v>0 else RED for v in pack.direction]
    seen=np.array(seq[:,-1],bool)
    assert np.array_equal(seq[seen,0]*r.side,pack.direction.to_numpy())
    minutes=(r.signal_ns-r.seq_start_ns)/NS
    ts=pd.Timestamp(at,tz="UTC")
    stamp=ts.strftime("%Y-%m-%d  %H:%M:%S UTC")
    ix=(t>=r.seq_start_ns)&(t<=at)
    xt=(t[ix]-at)/NS
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.right":False,"axes.spines.top":False})
    fig,(p,v)=plt.subplots(2,1,figsize=(8.5,4.8),gridspec_kw={"height_ratios":[1.75,1]})
    p.plot(xt,mid[ix]-zero,color="#75848b",lw=1,alpha=.85,label="Фактический midpoint")
    px=(pack.end_ns.to_numpy()-at)/NS
    p.step(px,pack.close_px-zero,where="post",lw=1.5,c=BLUE,label="Закрытие пакета Renko")
    p.scatter(px,pack.close_px-zero,c=palette,s=21,zorder=4)
    p.axvline(0,c=INK,lw=1)
    p.scatter([0,0],[bid[signal_index]-zero,ask[signal_index]-zero],s=36,marker="_",c=INK,zorder=5,label="Bid и ask сигнала")
    for sign in [-1,1]:p.axhline(sign*2*step,c="#888",ls=":",alpha=.65,lw=.7)
    look=max(3*step,np.max(np.abs(mid[ix]-zero))*1.24)
    for feature,label,color in [("o_day_vwap_dist","VWAP дня","#956db4"),("o_london_vwap_dist","VWAP Лондона","#4551a7")]:
        relative=-r.side*x[STATIC.index(feature)]*step
        if np.isfinite(relative) and abs(relative)<look:
            p.scatter([0],[relative],s=28,facecolors="none",edgecolors=color,label=label)
    for feature,sign in [("zone_forward_distance",1),("zone_behind_distance",-1)]:
        relative=sign*r.side*x[STATIC.index(feature)]*step
        if np.isfinite(relative) and abs(relative)<=look:
            p.hlines(relative,px[-2],0,colors="#996d13",linestyles="dashed",lw=1.3,label="POI к моменту решения")
    p.set_ylabel("USD/oz от\nmidpoint сигнала")
    p.set_xlabel("Секунды до сигнала")
    labels,values=p.get_legend_handles_labels()
    groups=dict(zip(values,labels));p.legend(groups.values(),groups.keys(),fontsize=7,loc="best",ncol=2,frameon=False)
    effort=np.expm1(seq[seen,6]);v.bar(np.arange(1,len(pack)+1),effort,color=palette,alpha=.82)
    missing=np.flatnonzero(~np.isfinite(effort))
    if len(missing):v.scatter(missing+1,np.zeros(len(missing)),c=INK,marker="x",label="Не определено")
    v.set_ylabel("Контракты\nна доллар");v.set_xlabel("Завершённый пакет, от старого к новому")
    v.xaxis.set_major_locator(MaxNLocator(integer=True));v.set_xlim(.4,len(pack)+.6)
    for ax in [p,v]:ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True)
    fig.suptitle(f"{case_id}   ·   Re{round(100*step)}  {side}   ·   подтверждение {r.confirmation}",x=.1,ha="left",fontweight="bold",fontsize=15)
    fig.text(.1,.90,f"{stamp}   ·   спред {r.x_spread:.2f}   ·   два тела {2*step:.2f} USD/oz   ·   горизонт 15 мин",color=INK)
    fig.subplots_adjust(left=.11,right=.98,bottom=.12,top=.83,hspace=.66)
    if not (OUT/"blind_review.json").exists():
        fig.savefig(OUT/"prefix"/(case_id+".png"),dpi=135)
    plt.close(fig)
    fill=int(r.entry_ns);exit_at=int(r.exit_ns)
    end=min(int(t[-1]),fill+900*NS)
    ok=fill<=t[-1]
    ai=t.searchsorted(fill,"right")-1
    xi=t.searchsorted(exit_at,"right")-1 if exit_at>=0 else -1
    actual_entry=(ask[ai] if r.side==1 else bid[ai]) if ok else np.nan
    actual_exit=(bid[xi] if r.side==1 else ask[xi]) if xi>=0 else np.nan
    if xi>=0:np.testing.assert_allclose(r.side*(actual_exit-actual_entry),r.cash_follow,atol=1e-5)
    d=np.array([r.cash_follow,r.cash_invert])
    fig,ax=plt.subplots(figsize=(8.5,4.8))
    after=(t>=at)&(t<=end)
    timeline=(t[after]-at)/NS
    ax.fill_between(timeline,bid[after]-zero,ask[after]-zero,color="#899ca5",alpha=.30)
    ax.plot(timeline,mid[after]-zero,c="#53717d",lw=.9,label="Midpoint и диапазон bid/ask")
    if ok:
        ax.scatter([(fill-at)/NS],[actual_entry-zero],s=50,c=BLUE,marker=">",label="Вход по нативной стороне",zorder=4)
        for sign in [-1,1]:ax.axhline(mid[ai]+sign*2*step-zero,c="#757575",ls=":",lw=.9)
    if xi>=0:
        ax.scatter([(exit_at-at)/NS],[actual_exit-zero],c=RED,marker="x",s=65,label="Фактический выход",zorder=5)
        ax.axvline((exit_at-at)/NS,c=RED,lw=.9,alpha=.7)
    if np.isfinite(r.y_dir):
        k=t.searchsorted(r.maturity_15_ns)
        ax.scatter([(t[k]-at)/NS],[mid[k]-zero],c=GREEN,marker="D",s=34,label="Первое касание двух тел",zorder=5)
    ax.set_xlabel("Секунды от сигнала, доступная поддержка до 15 минут")
    ax.set_ylabel("USD/oz от midpoint сигнала")
    ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=8)
    pnl="исход неизвестен" if np.isnan(d[0]) else f"по механике {d[0]:+.2f}   ·   против {d[1]:+.2f} USD/oz"
    fig.suptitle(f"{case_id}   ·   Re{round(100*step)}  {side}   ·   исполнение",x=.1,ha="left",fontweight="bold",fontsize=15)
    fig.text(.1,.90,stamp+"   ·   "+pnl,color=INK);fig.subplots_adjust(left=.1,right=.98,bottom=.14,top=.83)
    if not (OUT/"blind_review.json").exists():
        fig.savefig(OUT/"outcome"/(case_id+".png"),dpi=135)
    plt.close(fig)
    mark_end=min(int(r.maturity_15_ns) if np.isfinite(r.y_dir) else end,end)
    ix=(t>=fill)&(t<=mark_end)
    shadow=(bid[ix]-actual_entry) if r.side==1 else (actual_entry-ask[ix])
    if ok:
        shadow=np.r_[-(ask[ai]-bid[ai]),shadow]
    return (dict(case_id=case_id,side=side,decision_second=int(at//NS%86400),date=r.date,utc=stamp,
                 origin_id=int(r.origin_id),scale=step,spread=float(r.x_spread),visible_packets=int(seen.sum())),
            dict(case_id=case_id,selection=category,side=side,origin_id=int(r.origin_id),entry=float(actual_entry),
                exit=float(actual_exit),entry_lag_s=.1,exit_reason=r.exit_reason,actual_cash=r.cash_follow,invert_cash=r.cash_invert,
                first_follows=r.y_dir,first_s=None if not np.isfinite(r.y_dir) else (int(r.maturity_15_ns)-at)/NS,
                exit_s=None if xi<0 else (exit_at-at)/NS,supported_s=(end-at)/NS,
                mark_mae_to_first=max(0.,-shadow.min()) if len(shadow) else None,
                mark_mfe_to_first=max(0.,shadow.max()) if len(shadow) else None))


def clean(obj):
    if isinstance(obj,np.generic):return clean(obj.item())
    if isinstance(obj,list): return [clean(k) for k in obj]
    if isinstance(obj,dict):return {k:clean(v) for k,v in obj.items()}
    if isinstance(obj,float) and not math.isfinite(obj):return None
    return obj


def main():
    for p in ["prefix","outcome"]:(OUT/p).mkdir(parents=True,exist_ok=True)
    inp=HERE/"initial";meta=pd.read_parquet(inp/"meta.parquet");bank=np.load(inp/"arrays.npz")
    selected,absent=choose(meta,bank)
    cat,sessions,_=sources();prefix=[];outcomes=[]
    seq=bank["seq"];static=bank["static"]
    for i,(category,r) in enumerate(selected):
        case_id=f"K{i+1:02d}"
        h,o=draw(case_id,r,seq[r.origin_id],static[r.origin_id],sample(r,cat,sessions),category)
        prefix.append(h);outcomes.append(o)
    prefix_text=json.dumps(clean({"cases":prefix}),indent=2)
    if (OUT/"blind_review.json").exists():
        assert (OUT/"prefix_cases.json").read_text(encoding="utf-8")==prefix_text
    else:
        (OUT/"prefix_cases.json").write_text(prefix_text,encoding="utf-8")
    (OUT/"revealed_cases.json").write_text(json.dumps(clean({"cases":outcomes,"absent":absent}),indent=2),encoding="utf-8")
    print("prepared neutral prefix ids",[c["case_id"] for c in prefix],flush=True)


if __name__=="__main__":main()
