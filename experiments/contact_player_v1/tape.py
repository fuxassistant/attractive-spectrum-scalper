"""First-contact, response and two separately censored counterfactual trades on frozen GC walls."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.landmark_rules_v1 import context,engine

OUT=Path("research_results/contact_player_v1")
COL={k:i for i,k in enumerate(context.FEATURES)}
BASE=["side","elapsed","width","inward_location","entry_room","room_net_ref","entry_stop_distance",
      "exit_quote_stop_distance","spread","lower_id","upper_id"]
ORIENT=["inward_displacement_15s","inward_flow","support_balance","inward_book_imbalance"]
PATH=["elapsed","inward_move","max_inward_move","max_outward_move","efficiency","spread_change",
      "quote_giveback","wall_seconds","inward_flow_change","support_change","volume_rate_change",
      "vwap60_z_change","features_known"]
# Every snapshot is causally available on its own clock. A later head also sees the first state.
def names(prefix,cols):
    return [prefix+"_"+c for c in cols]
TOUCH_GROUPS={
    "geometry":names("touch",BASE+context.GROUPS["geometry"]),
    "rich":names("touch",BASE+ORIENT+context.FEATURES),
}
RESPONSE_GROUPS={
    "geometry":TOUCH_GROUPS["geometry"]+names("response",BASE+context.GROUPS["geometry"])+names("path",PATH[:8]),
    "rich":TOUCH_GROUPS["rich"]+names("response",BASE+ORIENT+context.FEATURES)+names("path",PATH),
}
TOUCH_FEATURES=TOUCH_GROUPS["rich"]
RESPONSE_FEATURES=RESPONSE_GROUPS["rich"]

def day_paths():
    paths={}
    for root in (context.ROOT,engine.OUT/"feb_days",OUT/"archives/earlier",OUT/"archives/forward"):
        if not root.is_dir():
            continue
        for path in root.iterdir():
            if root.parent==OUT/"archives" and not (path/"receipt.json").is_file():
                continue
            if (path/"features.parquet").is_file() and (path/"fast.parquet").is_file():
                if path.name in paths:
                    raise ValueError(f"Date collision: {path.name}")
                paths[path.name]=path
    return [paths[day] for day in sorted(paths)]

def quote_window(d,i):
    t=d["t_ns"]
    origin=t[i]
    stop=t.searchsorted(origin+engine.SPAN*engine.SECOND)
    offsets=((t[i:stop]-origin)//engine.SECOND).astype(int)
    good=np.zeros(engine.SPAN,bool)
    good[offsets]=d["quote_valid"][i:stop] & (d["epoch"][i:stop]==d["epoch"][i])
    values=[]
    for field in ("bid","ask","mid"):
        arr=np.full(engine.SPAN,np.nan)
        arr[offsets]=d[field][i:stop]
        values.append(arr)
    return (*values,good)

def first_contact(mid,good,lo,hi):
    for j in range(360):
        if not good[j]:
            return -1,0,"gap"
        z=(mid[j]-lo)/(hi-lo)
        if z<=-.20 or z>=1.20:
            return -1,0,"broken"
        side=1 if -.12<z<=.22 else -1 if .78<=z<1.12 else 0
        if side:
            return j,side,"touched"
    return -1,0,"expired"

def response(mid,good,lo,hi,j,side):
    for t in range(j+1,j+13):
        if not good[t]:
            return -1,"gap"
        z=(mid[t]-lo)/(hi-lo) if side==1 else (hi-mid[t])/(hi-lo)
        if z<=-.12 or z>=.46:
            return -1,"invalidated"
        if z>.22:
            return t,"confirmed"
    return -1,"expired"

def known_value(row,field):
    return row[COL[field]] if row[COL[field+"__known"]] else np.nan

def snapshot(prefix,d,k,q,j,lo,hi,side,lower_id,upper_id):
    bid,ask,mid,_=q
    row=d["x"][k]
    value=dict(zip(context.FEATURES,row))
    paid=ask[j] if side==1 else bid[j]
    mark=bid[j] if side==1 else ask[j]
    w=hi-lo
    stop=lo-.12*w if side==1 else hi+.12*w
    inward=(mid[j]-lo)/w if side==1 else (hi-mid[j])/w
    room=side*((lo+hi)/2-paid)
    spread=ask[j]-bid[j]
    buy,sell=[known_value(row,k) for k in ("trade_buy_5s","trade_sell_5s")]
    flow=side*(buy-sell)/(buy+sell) if np.isfinite(buy+sell) and buy+sell>0 else np.nan
    ab,rb,aa,ra=[known_value(row,k) for k in ("add_bid_5s","remove_bid_5s","add_ask_5s","remove_ask_5s")]
    support=side*((ab-rb)-(aa-ra))/(1+ab+rb+aa+ra)
    value.update(side=side,elapsed=j,width=w,inward_location=inward,entry_room=room,
        room_net_ref=room-engine.FEE-.5*spread,entry_stop_distance=side*(paid-stop),
        exit_quote_stop_distance=side*(mark-stop),spread=spread,lower_id=lower_id,upper_id=upper_id,
        inward_displacement_15s=side*known_value(row,"displacement_15s"),inward_flow=flow,
        support_balance=support,inward_book_imbalance=side*known_value(row,"imbalance_l1"))
    return {prefix+"_"+k:v for k,v in value.items()}

def response_path(q,j,r,side,lo,hi,touch,reply):
    bid,ask,mid,_=q
    w=hi-lo
    move=side*(mid[j:r+1]-mid[j])/w
    gross_path=np.abs(np.diff(move)).sum()
    marks=bid if side==1 else ask
    net_marks=side*(marks[j:r+1]-marks[j])/w
    inside=(mid[j:r+1]-lo)/w if side==1 else (hi-mid[j:r+1])/w
    delta=lambda name:reply["response_"+name]-touch["touch_"+name]
    vwap="vwap_exact_60s_z"
    vol="vwap_exact_60s_volume_rate"
    known=lambda name:bool(touch["touch_"+name+"__known"] and reply["response_"+name+"__known"])
    values=[r-j,move[-1],move.max(),-move.min(),move[-1]/gross_path if gross_path else 0.,
            delta("spread"),net_marks.max()-net_marks[-1],(inside<=.22).sum(),delta("inward_flow"),
            delta("support_balance"),delta(vol) if known(vol) else np.nan,
            side*delta(vwap) if known(vwap) else np.nan,known(vwap) and known(vol)]
    return dict(zip(names("path",PATH),values))

def leg(prefix,q,start,side,lo,hi,wait_state):
    result=dict(entry_fill=-1,exit_signal=-1,exit_fill=-1,entry_price=np.nan,exit_price=np.nan,
                gross=np.nan,net=np.nan,execution="unknown_wait",reason=None)
    if start<0:
        if wait_state!="gap":
            result.update(net=0.,gross=0.,execution="no_order")
    else:
        tr,unknown=engine.simulate(*q,lo,hi,.22,False,.5,.12,120,False,False,start,side)
        if unknown:
            if not q[3][start+1]:
                result["execution"]="unknown_fill"
            else:
                result.update(execution="unknown_exit",entry_fill=start+1,
                              entry_price=q[1 if side==1 else 0][start+1])
        else:
            if len(tr)!=1:
                raise ValueError("Expected one counterfactual trade")
            rec=dict(zip(engine.FIELDS,tr[0]))
            result.update({k:int(rec[k]) for k in ("entry_fill","exit_fill","exit_signal")})
            result.update({k:float(rec[k]) for k in ("entry_price","exit_price","gross","net")})
            result.update(reason=engine.REASONS[int(rec["reason"])],execution="closed")
    return {prefix+"_"+k:v for k,v in result.items()}

def build_day(day,date):
    schedule=[]
    opportunities=[]
    times=day["t_ns"]
    zero=pd.Timestamp(date,tz="UTC").value
    for origin in range(zero,zero+86400*engine.SECOND,engine.SPAN*engine.SECOND):
        i=times.searchsorted(origin)
        exists=i<len(times) and times[i]==origin
        valid=bool(exists and day["valid"][i] and day["inside"][i])
        base=dict(date=date,anchor_ns=origin+engine.SECOND)
        j,side,state=-1,0,"ineligible"
        if valid:
            lo,hi=day["B"][i],day["C"][i]
            q=quote_window(day,i)
            j,side,state=first_contact(q[2],q[3],lo,hi)
        schedule.append(dict(**base,eligible=valid,contact_state=state,has_contact=j>=0,touch_offset=j))
        if j<0:
            continue
        b,c=int(day["b_id"][i]),int(day["c_id"][i])
        r,decision=response(q[2],q[3],lo,hi,j,side)
        src_at=lambda index:times.searchsorted(origin+index*engine.SECOND)
        touch=snapshot("touch",day,src_at(j),q,j,lo,hi,side,b,c)
        reply={}
        if r>=0:
            reply=snapshot("response",day,src_at(r),q,r,lo,hi,side,b,c)
            reply.update(response_path(q,j,r,side,lo,hi,touch,reply))
        opportunities.append(dict(**base,B=lo,C=hi,b_id=b,c_id=c,side=side,touch_offset=j,response_offset=r,
                 wait_state=decision,**touch,**reply,**leg("now",q,j,side,lo,hi,"immediate"),
                 **leg("wait",q,r,side,lo,hi,decision)))
    return schedule,opportunities

def run():
    OUT.mkdir(exist_ok=True,parents=True)
    clocks=[]
    opp=[]
    paths=day_paths()
    for path in paths:
        s,e=build_day(context.load_day(path.resolve()),path.name)
        clocks.extend(s)
        opp.extend(e)
    book=pd.DataFrame(opp)
    assert not book.anchor_ns.duplicated().any()
    for key in ("now","wait"):
        missing=book[key+"_execution"].str.startswith("unknown")
        assert np.array_equal(missing,book[key+"_net"].isna())
    book.to_parquet(OUT/"opportunities.part",index=False)
    (OUT/"opportunities.part").replace(OUT/"opportunities.parquet")
    pd.DataFrame(clocks).to_parquet(OUT/"schedule.part",index=False)
    (OUT/"schedule.part").replace(OUT/"schedule.parquet")
    (OUT/"tape_schema.json").write_text(json.dumps(dict(TOUCH_GROUPS=TOUCH_GROUPS,RESPONSE_GROUPS=RESPONSE_GROUPS,
                 dates=[p.name for p in paths],n=len(book),clock_rows=len(clocks)),indent=2),encoding="utf8")
    print(len(clocks),len(book),book.wait_state.value_counts().to_dict())

if __name__=="__main__":
    run()

