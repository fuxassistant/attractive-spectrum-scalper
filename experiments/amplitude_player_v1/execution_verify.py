"""Independent raw M1 path and single-account audit; external sources require both decision seals and scored receipt."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


MARKS=["open","high","low","close","tick_volume"]
GATE_FEATURES=["age_min","remaining_min","net_r","close_peak_net_r","open_close_mae_r","open_close_giveback_r",
               "target_left_r","stop_distance_r","body_r","range_r","close_step_r","volume_ratio"]
MANAGED={"player","active_player","positive_value","mechanical_managed"}
OWNER={"player":"primary","same_entry_hard":"primary","active_player":"active","active_same_entry_hard":"active",
       "positive_value":"positive","positive_same_entry_hard":"positive",
       "mechanical_hard":"mechanical","mechanical_managed":"mechanical","wait":"wait"}


def sha(file):
    with file.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def load(file):return json.loads(file.read_text(encoding="utf8"))


class Checks:
    def __init__(self):self.count=Counter()
    def match(self,name,actual,expected):
        a=np.asarray(actual);b=np.asarray(expected)
        if a.shape!=b.shape:raise ValueError((name,"shape",a.shape,b.shape))
        if np.issubdtype(b.dtype,np.number) or b.dtype==bool:
            ok=np.isclose(a.astype(float),b.astype(float),rtol=0,atol=2e-7,equal_nan=True)
        else:
            ok=a==b
        if not np.all(ok):
            i=np.flatnonzero(~ok)[:4];raise ValueError((name,np.ravel(a)[i].tolist(),np.ravel(b)[i].tolist()))
        self.count[name]+=int(a.size)


def excursions(prices,entry,side):
    change=np.r_[0.,side*(np.asarray(prices)-entry)]
    return float(-change.min()),float(np.max(np.maximum.accumulate(change)-change))


def gate_path(book,row,cost):
    t=int(row.fill_minute);h=int(row.hold_min);side=row.side;r=row.risk_unit
    start=book.get(t);known=lambda s: s is not None and np.isfinite(s[0]) and s[0]>0
    dead=dict(gate_status=2,gate_minute=-1)
    if not known(start):return dict(**dead,entry_price=np.nan)
    paid=start[0];observed=[];closes=[];prev=paid
    for j in range(t,t+h):
        s=book.get(j)
        if not known(s) or not np.isfinite(s[:4]).all():return dict(**dead,entry_price=paid)
        op,hi,lo,cl,vol=s
        observed.extend((op,cl));closes.append(side*(cl-paid))
        if side*(cl-row.stop_price)<=0 or side*(cl-row.target_price)>=0 or j+1==t+h:
            return dict(gate_status=0,gate_minute=-1,entry_price=paid)
        if closes[-1]-cost>=.25*r-1e-10:
            mae,dd=excursions(observed,paid,side)
            vs=[book[k][4] for k in range(j-5,j) if k in book]
            vr=vol/max(1.,float(np.mean(vs))) if len(vs)==5 and np.isfinite(vs).all() else np.nan
            values=[j+1-t,t+h-(j+1),(closes[-1]-cost)/r,(max(closes)-cost)/r,mae/r,dd/r,
                    side*(row.target_price-cl)/r,side*(cl-row.stop_price)/r,side*(cl-op)/r,(hi-lo)/r,side*(cl-prev)/r,vr]
            return dict(gate_status=1,gate_minute=j+1,entry_price=paid,**dict(zip(GATE_FEATURES,values)))
        prev=cl
    return dict(gate_status=0,gate_minute=-1,entry_price=paid)


def path(book,row,gate,arm,cost):
    t=int(row.fill_minute);h=int(row.hold_min);side=row.side;r=row.risk_unit
    value=dict(status=2,filled=False,entry_price=np.nan,fill_minute=-1,exit_price=np.nan,exit_minute=-1,
        hold_min=np.nan,gross=np.nan,net=np.nan,fee=np.nan,mae=np.nan,giveback=np.nan,amendments=0,
        requests=0,rejections=0,first_amend_minute=-1,exit_signal_minute=-1,reason="gap_before_fill",
        mae_intrabar=np.nan,intrabar_dd_lower=np.nan,intrabar_dd_upper=np.nan,last_stop=np.nan)
    tick=.01;target=row.target_price;st=row.stop_price
    trail_width=(0.,.75*r,.35*r)[arm];pending=None;exit_due=None
    marks=[];closes=[];lo_path=[];hi_path=[]
    for j in range(t,t+h+1):
        bar=book.get(j)
        if bar is None or not np.isfinite(bar[0]) or bar[0]<=0:return value
        op=bar[0]
        if j==t:paid=op;value.update(filled=True,entry_price=paid,fill_minute=t,reason="gap_after_fill")
        marks.append(op);lo_path.append(op);hi_path.append(op)
        if j==t+h or exit_due:
            mae,dd=excursions(marks,paid,side)
            maei,dd_min=excursions(lo_path,paid,side);_,dd_max=excursions(hi_path,paid,side)
            gross=side*(op-paid)
            value.update(status=1,exit_price=op,exit_minute=j,hold_min=j-t,gross=gross,net=gross-cost,fee=cost,
                   mae=mae,giveback=dd,reason=exit_due or "timeout",mae_intrabar=maei,
                   intrabar_dd_lower=dd_min,intrabar_dd_upper=dd_max,last_stop=st)
            return value
        if pending is not None:
            if side*(op-pending)>=tick-1e-9 and side*(pending-st)>1e-9:
                st=pending;value["amendments"]+=1
                if value["first_amend_minute"]<0:value["first_amend_minute"]=j
            else:value["rejections"]+=1
            pending=None
        if not np.isfinite(bar[:4]).all():return value
        _,high,low,cl,_=bar
        adverse,fav=(low,high) if side>0 else (high,low)
        # Enumerate the two possible extreme orders. The running maximum after a bar
        # is identical either way, so concatenation gives the sharp drawdown bounds.
        lo_path.extend([adverse,fav,cl]);hi_path.extend([fav,adverse,cl]);marks.append(cl);closes.append(cl)
        if side*(cl-target)>=0:exit_due="target"
        elif side*(cl-st)<= (1e-9 if value["amendments"] else 0.):
            exit_due="trailing_stop" if value["amendments"] else "hard_stop"
        if exit_due:value["exit_signal_minute"]=j+1
        elif arm and gate["gate_status"]==1 and gate["gate_minute"]<=j+1<t+h:
            best=max(closes) if side>0 else min(closes)
            proposed=side*math.floor((side*best-trail_width)*100+1e-8)/100
            if side*(proposed-st)>1e-9 and side*(cl-proposed)>=tick-1e-9:
                pending=proposed;value["requests"]+=1
    raise ValueError("Unreachable end of position")


def both_tables(bars,events,gates,ledger,checks,cost=.50):
    quotes=dict(zip(bars.minute.to_numpy(),bars[MARKS].to_numpy(float)))
    expected=[];states=[]
    for row in events.itertuples(index=False):
        g=gate_path(quotes,row,cost);states.append(dict(event_id=row.event_id,**g))
        for arm in range(3):
            vals=path(quotes,row,g,arm,cost)
            if vals["status"]==1:
                n,m,d,r=vals["net"],vals["mae"],vals["giveback"],row.risk_unit
                vals["strict"]=n>=.5*r-1e-8 and m<=.75*r+1e-8 and d<=r+1e-8
                vals["favorable"]=n>1e-8 and m<=1.5*r+1e-8 and d<=2*r+1e-8
            expected.append(dict(event_id=row.event_id,arm=arm,**vals))
    g=pd.DataFrame(states).set_index("event_id").sort_index();x=gates.set_index("event_id").sort_index()
    checks.match("gate_clock_roster",x.index,g.index)
    for k in ["gate_status","gate_minute","entry_price",*GATE_FEATURES]:
        target=g[k] if k in g else np.full(len(g),np.nan);checks.match("gate_"+k,x[k],target)
    e=pd.DataFrame(expected).set_index(["event_id","arm"]).sort_index()
    actual=ledger.set_index(["event_id","arm"]).sort_index()
    checks.match("paired_order_roster",actual.index.to_numpy(),e.index.to_numpy())
    for col in e:
        if col in ("strict","favorable"):
            checks.match("mature_grade_"+col,actual.loc[e.status.eq(1),col].astype(bool),e.loc[e.status.eq(1),col].astype(bool))
            checks.match("unresolved_grade_"+col,actual.loc[e.status.eq(2),col].isna(),np.ones(e.status.eq(2).sum(),bool))
        else:checks.match("raw_"+col,actual[col],e[col])
    return e.reset_index()


def economic_book(folder,src,raw,checks):
    outcomes=raw.set_index(["event_id","arm"]);recorded=pd.read_parquet(folder/"score/ledger.parquet")
    orders=pd.read_parquet(folder/"entry_orders.parquet").set_index("episode_id")
    predictions=pd.read_parquet(folder/"entry_values.parquet");stops=pd.read_parquet(folder/"stop_values.parquet").set_index("event_id")
    episode=pd.read_parquet(src/"episodes.parquet",columns=["episode_id"]).set_index("episode_id")
    event=pd.read_parquet(src/"events.parquet",columns=["event_id","episode_id","decision_minute","side","risk_unit"]).set_index("event_id")
    cfg=load(folder.parent/"learner_dev_v1"/"fit_receipt.json")
    value=predictions.v_managed_cash.round(8).to_numpy()
    for tag,threshold in (("primary",cfg["primary_margin"]),("active",cfg["active_threshold"])):
        take=np.zeros(len(value),bool) if threshold is None else (value>threshold if tag=="primary" else value>=threshold)
        checks.match(tag+"_entry_threshold",predictions["enter_"+tag],take)
    checks.match("ungated_always_hard",stops.loc[~stops.gate_status.eq(1),"stop_action"],np.zeros(stops.gate_status.ne(1).sum(),int))
    gate_live=stops[stops.gate_status.eq(1)]
    rr=event.loc[gate_live.index,"risk_unit"].to_numpy()
    utilities=[np.zeros(len(gate_live))]
    for arm in ("moderate","tight"):
        utilities.append(gate_live[arm+"_delta_cash"].to_numpy()-.10*gate_live[arm+"_p_loss_025r"].to_numpy()*rr-.025*rr)
    chosen=np.round(np.stack(utilities,axis=1),8).argmax(axis=1)
    checks.match("protection_selected_using_gain_and_tail",gate_live.stop_action,chosen)
    checks.match("independent_slot_grid",np.sort(orders.index),np.sort(episode.index))
    for tag in ("primary","active","positive","mechanical","wait"):
        selected={}
        for r in predictions.itertuples(index=False):
            if tag=="wait" or (tag=="primary" and not r.enter_primary) or (tag=="active" and not r.enter_active):continue
            if tag=="positive" and np.round(r.v_managed_cash,8)<=0:continue
            rank=(r.decision_minute,0. if tag=="mechanical" else -r.v_managed_cash,r.event_id)
            if r.episode_id not in selected or rank<selected[r.episode_id]:selected[r.episode_id]=rank
        checks.match("earliest_chosen_entry_"+tag,orders[tag],[selected[k][2] if k in selected else -1 for k in orders.index])
    details=[]
    for role,group in recorded.groupby("role",sort=False):
        group=group.set_index("episode_id").sort_index()
        checks.match("capital_slots_"+role,group.index,np.sort(orders.index))
        ref=OWNER[role];planned=orders.loc[group.index,ref]
        checks.match("entry_role_"+role,group.event_id,planned)
        for episode_id,r in group.iterrows():
            code=int(r.event_id)
            if code<0:
                checks.match("idle_cash",r[["net","gross","status","amendments"]].to_numpy(float),[0.,0.,0.,0.])
                checks.match("idle_is_not_filled",[r.filled,r.sent,r.closed,r.unknown],[False]*4)
                continue
            meta=event.loc[code];st=stops.loc[code];arm=int(st.stop_action) if role in MANAGED else 0
            checks.match("released_same_episode",[meta.episode_id,meta.decision_minute,meta.side],[episode_id,r.decision_minute,r.side])
            checks.match("frozen_protection",[r.arm,r.gate_status,r.gate_minute],[arm,st.gate_status,st.gate_minute])
            if arm:checks.match("protection_requires_live_gate",[st.gate_status],[1])
            econ=outcomes.loc[(code,arm)]
            for c in ("status","filled","net","gross","mae","giveback","exit_minute","fill_minute","hold_min","amendments"):
                checks.match("selected_cash_"+c,[r[c]],[econ[c]])
            if econ.status==1:
                checks.match("known_trade_grades",[r.strict,r.favorable],[econ.strict,econ.favorable])
                checks.match("proven_position_cap",[econ.exit_minute<=episode_id+120,econ.hold_min<=9],[True,True])
        details.append(dict(role=role,slots=len(group),submitted=int(group.sent.sum()),closed=int(group.closed.sum()),
                            unpriced=int(group.unknown.sum()),net=float(group.net.sum())))
    accounts=pd.read_csv(folder/"score/accounts.csv");cal=load(folder.parent/"test_dates.json")
    for r in accounts.itertuples():
        restrict=set(cal[r.cohort]) if r.cohort in cal else set(recorded.date)
        seen=recorded[recorded.role.eq(r.role)&recorded.date.isin(restrict)]
        for key,expected in (("slots",len(seen)),("sent",seen.sent.sum()),("filled",seen.filled.sum()),
               ("closed",seen.closed.sum()),("unknown",seen.unknown.sum()),("unknown_after_fill",(seen.unknown&seen.filled).sum()),
               ("observed_net",seen.net.sum()),("gross",seen.gross.sum()),("strict",seen.strict.sum()),("favorable",seen.favorable.sum())):
            checks.match("published_accounts_"+key,[getattr(r,key)],[expected])
    for r in pd.read_csv(folder/"score/fixed_clock_costs.csv").itertuples():
        wanted=set(cal[r.cohort]) if r.cohort in cal else set(recorded.date)
        seen=recorded[(recorded.role==r.role)&recorded.date.isin(wanted)]
        closed=seen[seen.closed]
        checks.match("fixed_entry_exit_cost_stress",[r.known_net,r.closed,r.unknown],
               [float(np.sum(closed.gross.to_numpy()-r.flat_roundtrip)),len(closed),seen.unknown.sum()])
    for r in pd.read_csv(folder/"score/paired.csv").itertuples():
        wanted=set(cal[r.cohort]) if r.cohort in cal else set(recorded.date)
        v=recorded[recorded.date.isin(wanted)]
        a=v[v.role==r.role].sort_values("episode_id").reset_index(drop=True)
        b=v[v.role==r.reference].sort_values("episode_id").reset_index(drop=True)
        checks.match("common_calendar_for_contrast",a.episode_id,b.episode_id)
        measurable=a.net.notna()&b.net.notna()
        same=a.event_id.eq(b.event_id)&a.arm.eq(b.arm)
        if (r.role in MANAGED)!=(r.reference in MANAGED):same&=~(a.unknown&a.gate_status.eq(2))
        delta=(a.net-b.net).where(~same,0.)
        day=delta.groupby(a.date).sum()
        iso=pd.to_datetime(day.index).isocalendar()
        week=day.groupby([iso.year.to_numpy(),iso.week.to_numpy()]).sum().to_numpy()
        low=high=np.nan
        if len(week)>=5:
            rng=np.random.default_rng(1281);samples=rng.integers(len(week),size=(10000,len(week)))
            low,high=np.quantile(week[samples].sum(1),[.025,.975])
        checks.match("paired_cash_uncertainty",
               [r.common_known,r.identical_unknown,r.unresolved,r.paired_delta,r.week_low,r.week_high,r.changed_cash],
               [measurable.sum(),((~measurable)&same).sum(),delta.isna().sum(),delta.sum(),low,high,(abs(delta)>1e-8).sum()])
    return details


def run(root,scope):
    checks=Checks();out=root/"execution_independent_v1";out.mkdir(exist_ok=True)
    if scope=="dev_all":
        years={}
        for year in range(2012,2026):
            src=root/"events_dev_v1"/str(year);result=root/"execution_dev_v1"/str(year)
            bars=pd.read_parquet(src/"bars.parquet");events=pd.read_parquet(src/"events.parquet")
            raw=both_tables(bars,events,pd.read_parquet(result/"decisions.parquet"),pd.read_parquet(result/"ledger.parquet"),checks)
            years[year]=dict(events=len(events),paths=len(raw),development_receipt=sha(result/"complete.json"))
            print("independent development",year,len(events),flush=True)
        (out/"dev_all.json").write_text(json.dumps(dict(status="PASS",scope=scope,source=sha(Path(__file__)),
                     years=years,checks=dict(checks.count),input=sha(root/"execution_dev_v1"/"complete.json")),indent=2),encoding="utf8")
        return
    if scope=="dev":
        src=root/"events_dev_v1/2025";execroot=root/"execution_dev_v1/2025"
        bars=pd.read_parquet(src/"bars.parquet");events=pd.read_parquet(src/"events.parquet").iloc[::3]
        x=pd.read_parquet(execroot/"decisions.parquet");l=pd.read_parquet(execroot/"ledger.parquet")
        raw=both_tables(bars,events,x[x.event_id.isin(events.event_id)],l[l.event_id.isin(events.event_id)],checks)
        details=[];lineage={"source":sha(src/"complete.json"),"development":sha(execroot/"complete.json")}
    else:
        folder=root/f"{scope}_run_v1";src=root/f"events_{scope}_v1/2026"
        scored=load(folder/"scored.json");actions=load(folder/"action_seal.json");entry=load(folder/"entry_seal.json")
        for actual,expected in [(sha(folder/"action_seal.json"),scored["action_seal"]),(sha(folder/"entry_seal.json"),actions["entry_seal"]),
               (sha(root/"freeze.json"),entry["freeze"]),(sha(root/"freeze.json"),actions["freeze"]),
               (sha(folder/"entry_values.parquet"),entry["values"]),(sha(folder/"entry_orders.parquet"),entry["orders"]),
               (sha(folder/"actions.parquet"),actions["directions"]),(sha(folder/"stop_values.parquet"),actions["stops"]),
               (sha(folder/"gate_x.parquet"),actions["gate_x"]),(sha(src/"bars.parquet"),actions["bars"]),
               (sha(src/"events.parquet"),entry["source_events"]),(sha(src/"episodes.parquet"),entry["origins"]),
               (sha(folder/"score/event_outcomes.parquet"),scored["event_outcomes"]),(sha(folder/"score/receipt.json"),scored["score_receipt"])]:
            checks.match("immutable_provenance",[actual],[expected])
        if not entry["time_utc"]<=actions["time_utc"]<=scored["time_utc"]:raise ValueError("Invalid seal chronology")
        events=pd.read_parquet(src/"events.parquet");bars=pd.read_parquet(src/"bars.parquet")
        gates=pd.read_parquet(folder/"gate_x.parquet");ledger=pd.read_parquet(folder/"score/event_outcomes.parquet")
        raw=both_tables(bars,events,gates,ledger,checks);details=economic_book(folder,src,raw,checks)
        lineage={"entry_seal":sha(folder/"entry_seal.json"),"action_seal":sha(folder/"action_seal.json"),"scored":sha(folder/"scored.json")}
    rec=dict(status="PASS",scope=scope,source=sha(Path(__file__)),events=len(events),paths=len(raw),checks=dict(checks.count),
        result_reasons=raw.reason.value_counts().to_dict(),amended_paths=int(raw.amendments.gt(0).sum()),accounts=details,lineage=lineage)
    location=out/(scope+".json");location.write_text(json.dumps(rec,indent=2),encoding="utf8")
    print(scope,rec["status"],rec["events"],rec["paths"],sum(checks.count.values()),flush=True)


def compare(root):
    out=root/"execution_independent_v1"
    dates=load(root/"test_dates.json")
    rows=[]
    for scope in ("test","late"):
        verified=load(out/(scope+".json"))
        if verified["status"]!="PASS" or verified["source"]!=sha(Path(__file__)):
            raise ValueError("Both current independent replays must finish first")
        folder=root/f"{scope}_run_v1"/"score"
        ledger=pd.read_parquet(folder/"ledger.parquet")
        outcomes=pd.read_parquet(folder/"event_outcomes.parquet").set_index(["event_id","arm"])
        for cohort in (("primary","extension_only","extended") if scope=="test" else ("november",)):
            book=ledger[ledger.date.isin(dates[cohort])] if scope=="test" else ledger
            for managed,hard in (("player","same_entry_hard"),("positive_value","positive_same_entry_hard"),
                                 ("active_player","active_same_entry_hard"),("mechanical_managed","mechanical_hard")):
                a=book[book.role==managed].set_index("episode_id").sort_index()
                b=book[book.role==hard].set_index("episode_id").sort_index()
                assert a.index.equals(b.index) and a.event_id.equals(b.event_id) and a.filled.equals(b.filled)
                orders=a[a.sent]
                paths=outcomes.reindex(pd.MultiIndex.from_frame(orders[["event_id","arm"]]))
                common=a.net.notna()&b.net.notna();delta=(a.net-b.net)[common];changed=delta.abs().gt(1e-8)
                rows.append(dict(scope=scope,cohort=cohort,managed=managed,hard=hard,days=a.date.nunique(),
                    slots=len(a),orders=len(orders),filled=int(a.filled.sum()),closed=int(a.closed.sum()),
                    before_fill_unknown=int((a.unknown&~a.filled).sum()),after_fill_unknown=int((a.unknown&a.filled).sum()),
                    gate_unobservable=int(orders.gate_status.eq(2).sum()),gate_observed=int(orders.gate_status.eq(1).sum()),
                    trailing_chosen=int(orders.arm.ne(0).sum()),amended_trades=int(orders.amendments.gt(0).sum()),
                    amendments=int(paths.amendments.sum()),requests=int(paths.requests.sum()),rejections=int(paths.rejections.sum()),
                    common_known_slots=int(common.sum()),managed_net=round(float(a.net.sum()),6),hard_net=round(float(b.net.sum()),6),
                    paired_delta=round(float(delta.sum()),6),cash_changed=int(changed.sum()),better=int(delta.gt(1e-8).sum()),
                    worse=int(delta.lt(-1e-8).sum()),managed_strict=int(a.strict.sum()),hard_strict=int(b.strict.sum()),
                    managed_favorable=int(a.favorable.sum()),hard_favorable=int(b.favorable.sum())))
    pd.DataFrame(rows).to_csv(out/"protection_comparison.csv",index=False)
    inputs=["test.json","late.json","protection_comparison.csv"]
    (out/"audit_receipt.json").write_text(json.dumps(dict(status="PASS",source=sha(Path(__file__)),
        output_sha256={key:sha(out/key) for key in inputs},unit="USD per oz",rows=len(rows)),indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("scope",choices=("dev","dev_all","test","late","compare"))
    p.add_argument("--root",type=Path,default=Path("research_results/amplitude_player_v1"));a=p.parse_args()
    if a.scope=="compare":compare(a.root)
    else:run(a.root,a.scope)
