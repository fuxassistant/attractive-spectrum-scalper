"""Build the portable blind/reveal case inspector from native quotes and trades."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from plotly.offline import get_plotlyjs

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path.insert(0,str(RUN/"evaluation"))
import visual
from ledger import OLD,RESEARCH,NS


def numbers(a,digits=3):
    return [round(float(v),digits) if np.isfinite(v) else None for v in a]


def envelope(clock,values,width=2.):
    bins=np.floor(clock*60/width).astype(int)
    groups=np.r_[0,np.flatnonzero(np.diff(bins))+1,len(bins)]
    selected=[]
    for a,b in zip(groups[:-1],groups[1:]):
        arr=values[a:b]
        selected.extend([a,a+arr.argmin(),a+arr.argmax(),b-1])
    return np.unique(selected)


def vwap(t,tt,sz,px,start,minutes):
    quantity=np.r_[0.,np.cumsum(sz,dtype=float)]
    turnover=np.r_[0.,np.cumsum(sz*px,dtype=float)]
    left=tt.searchsorted(t-minutes*60*NS,"right")
    right=tt.searchsorted(t,"right")
    v=quantity[right]-quantity[left]
    valid=(v>0)&(t-minutes*60*NS>=start)
    return np.divide(turnover[right]-turnover[left],v,out=np.full(len(v),np.nan),where=valid)


def render(out):
    template=(HERE/"cases_template.html").read_text(encoding="utf-8")
    output=template.replace("/*__PLOTLY__*/",get_plotlyjs()).replace("__CASES__",json.dumps(out,ensure_ascii=False,allow_nan=False,separators=(",",":")))
    (RUN/"GC_training_cases.html").write_text(output,encoding="utf-8")
    print("cases",len(out),"bytes",len(output.encode("utf-8")))


def main():
    if "--layout" in sys.argv:
        existing=(RUN/"GC_training_cases.html").read_text(encoding="utf-8")
        encoded=existing.split('<script type="application/json" id="data">',1)[1].split('</script>',1)[0]
        render(json.loads(encoded))
        return
    vm=visual.module("old_visual_case",RESEARCH/"gc_break_risk_20261124/atlas/build_atlas.py")
    vm.NATIVE=vm.native.replay.source_catalog()
    vm.SESSION_ZERO=pd.read_csv(OLD/"data/sessions.csv").set_index(["date","symbol"]).zero
    from spectrum.features.renko import build_bricks
    cross=np.load(RUN/"multiscale/sequence.npz")
    banks={int(i):k for k,i in enumerate(cross["origin_id"])}
    samples=visual.choose()
    indices=[banks[row.origin_id] for _,row,_ in samples]
    poi=cross["seq"][indices,-1]
    pred=pd.read_csv(RUN/"evaluation/visual/case_forecasts.csv")
    areas=pd.read_parquet(RUN/"path/areas.parquet").set_index("origin_id")
    out=[]
    for idx,(key,row,category) in enumerate(samples):
        chart=vm.chart_data(row)
        t,bid,ask,mid=[chart[c] for c in ["t","bid","ask","mid"]]
        rel=(t-row.signal_ns)/(60*NS)
        keep=rel>=-60
        chosen=np.flatnonzero(keep)[envelope(rel[keep],mid[keep],4.)]
        keypoints=[chart["signal"],chart["entry"]]
        for end in [row.exit_ns,row.maturity_15_ns]:
            if t[0]<=end<=t[-1]:
                keypoints.append(t.searchsorted(end,"right")-1)
        chosen=np.unique(np.r_[chosen,keypoints])
        view=t[chosen]
        source=pq.read_table(vm.native.replay.TRADES/"trades"/(row.utc_date+".parquet"),
            columns=["ts_recv","price","size","side"],
            filters=[("ts_recv",">=",int(t[0])),("ts_recv","<=",int(t[-1]))])
        tt,px,qty,side=[source[c].to_numpy() for c in ["ts_recv","price","size","side"]]
        # Confirm native trade-price units before putting the VWAP on a quote-price axis.
        if len(px): assert abs(np.median(px)/np.median(mid)-1)<.15
        trade_side=np.select([side==66,side==65],[1,-1],0)
        midpoint=np.rint(mid*NS).astype(np.int64)
        changed=np.r_[True,np.diff(midpoint)!=0];changed[-1]=True
        zero=int(vm.SESSION_ZERO.loc[(row.date,row.symbol)])
        clocks={}
        for si,scale in enumerate([.5,1,1.5,2,5]):
            step=int(NS*scale)
            tf,mf=t[changed],midpoint[changed]
            align=np.flatnonzero((mf-zero)%step==0)
            packets=[]
            if len(align):
                at=align[0]
                df=build_bricks(tf[at:],mf[at:],tt,qty,trade_side,step_nano=step)
                df=df[df.complete & df.end_ns.ge(row.signal_ns-60*60*NS)]
                for p in df.itertuples():
                    delta=abs(p.progress_ticks*.1)
                    packets.append([round((p.end_ns-row.signal_ns)/(60*NS),5),round(p.close_px,2),
                                  int(p.batch_size),int(p.volume),round(p.volume/delta,1) if delta>0 else None,
                                  *numbers([p.early_imbalance,p.late_imbalance],2),bool(p.end_ns<=row.signal_ns)])
            z=poi[idx,si]
            observed=lambda index,sign: row.mid+sign*row.side*z[index]*scale if np.isfinite(z[index]) else np.nan
            clocks[str(int(scale*100))]=dict(b=packets,lines=numbers([observed(8,1),observed(11,-1)],2),
                tests=numbers([np.expm1(z[9]),np.expm1(z[12])],0))
        entry=chart["entry"]
        f=chart["eq"]
        i=bid[entry]-ask if row.side>0 else bid-ask[entry]
        prs=pred[pred.case_id==key]
        out.append(dict(id=key,date=row.date,utc=pd.Timestamp(row.signal_ns,tz="UTC").strftime("%H:%M:%S"),
            base=row.base,primary=int(row.scale*100),side=int(row.side),symbol=row.symbol,minutes=int(row.available_history_minutes),
            h=numbers(rel[chosen],7),past=(view<=row.signal_ns).tolist(),p=numbers(mid[chosen],2),ticks=clocks,
            v5=numbers(vwap(view,tt,qty,px,t[0],5),2),v30=numbers(vwap(view,tt,qty,px,t[0],30),2),
            daily=numbers([row.mid-row.side*row.scale*row.o_day_vwap_dist],2)[0],
            f=numbers(f[chosen],2),i=numbers(i[chosen],2),
            entry=round((row.entry_ns-row.signal_ns)/(60*NS),6),
            end=round((row.exit_ns-row.signal_ns)/(60*NS),6) if row.exit_ns>=0 else None,
            first=row.first_15,stop=row.exit_reason,cash=numbers([row.follow,row.opp],2),
            first_time=round((row.maturity_15_ns-row.signal_ns)/(60*NS),5) if row.first_15 in ("up","down") else None,
            gain=numbers(areas.loc[row.origin_id,["follow_gain_base","invert_gain_base"]]),
            loss=numbers(areas.loc[row.origin_id,["follow_loss_base","invert_loss_base"]]),
            source=numbers([row.x_contracts_per_dollar,row.mid,chart["bid"][chart["signal"]],chart["ask"][chart["signal"]]],2),
            models={k:numbers(g.iloc[0][["p_break","p_reach","p_follow"]],4) for k,g in prs.groupby("architecture")}))
    render(out)


if __name__=="__main__":main()
