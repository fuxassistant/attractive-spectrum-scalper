"""Historical one-slot player. The fill scorer is called only after the decision is resolved."""
import argparse
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from . import tape,learn
from experiments.landmark_rules_v1 import context,engine


def load_policy(role):
    receipt=json.loads((tape.OUT/"learner.json").read_text())
    path=tape.OUT/"actors.joblib"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=receipt["model_sha"]:
        raise ValueError("Frozen policy hash differs from receipt")
    bundle=joblib.load(path)
    if role=="selected":
        role=bundle["winner"]
    if role=="WAIT":
        return role,None,None
    model,mode=role.rsplit("_",1)
    return role,bundle["actors"][model],mode


def replay(day,origin,policy,min_reward_risk=None):
    role,actor,mode=policy
    times=day["t_ns"]
    i=times.searchsorted(origin)
    if int(origin//engine.SECOND)%engine.SPAN:
        raise ValueError("Expected a scheduled nine-minute grid boundary in UTC")
    out=dict(policy=role,slot_utc=str(pd.Timestamp(origin,unit="ns",tz="UTC")),decisions=[],order=False,net=0.)
    if i>=len(times) or times[i]!=origin or not day["valid"][i] or not day["inside"][i]:
        return dict(out,end="no_supported_corridor")
    lo,hi=day["B"][i],day["C"][i]
    low_id,high_id=int(day["b_id"][i]),int(day["c_id"][i])
    out.update(lower=lo,upper=hi,lower_name=context.LANDMARKS[low_id],upper_name=context.LANDMARKS[high_id])
    q=tape.quote_window(day,i)
    j,side,state=tape.first_contact(q[2],q[3],lo,hi)
    if j<0:
        return dict(out,end="before_touch_"+state)
    touch=tape.snapshot("touch",day,i+j,q,j,lo,hi,side,low_id,high_id)
    if role=="WAIT":
        return dict(out,end="skip",decisions=[dict(offset=j,action="skip")])
    decision,now,later=learn.choose_touch(actor,pd.DataFrame([touch]),mode)
    out["decisions"].append(dict(offset=j,side=int(side),action=decision[0],now_value=now[0],wait_value=later[0],
                                  net_room_estimate=touch["touch_room_net_ref"]))
    if decision[0]=="skip":return dict(out,end="skip")
    trigger=j
    if decision[0]=="wait":
        k,state=tape.response(q[2],q[3],lo,hi,j,side)
        if k<0:return dict(out,end="wait_"+state,net=None if state=="gap" else 0.)
        reply=tape.snapshot("response",day,i+k,q,k,lo,hi,side,low_id,high_id)
        path=tape.response_path(q,j,k,side,lo,hi,touch,reply)
        enter,score=learn.choose_response(actor,pd.DataFrame([{**touch,**reply,**path}]),mode)
        out["decisions"].append(dict(offset=k,action="enter" if enter[0] else "cancel",value=score[0],
                                     net_room_estimate=reply["response_room_net_ref"]))
        if not enter[0]:return dict(out,end="declined_at_response")
        trigger=k
    if min_reward_risk is not None:
        from .target_room import target_fraction
        fraction=target_fraction(lo,hi,side,q[0][trigger],q[1][trigger],min_reward_risk)
        if fraction is None:
            out["decisions"].append(dict(offset=trigger,action="veto_risk_or_room"))
            return dict(out,end="veto_risk_or_room")
        out["target_fraction"]=fraction
        fills,unknown=engine.simulate(*q,lo,hi,.22,False,fraction,.12,120,False,False,trigger,side)
        return dict(out,order=True,end="unknown" if unknown else "closed",
                    net=None if unknown else fills[0,8],execution=None if unknown else dict(zip(engine.FIELDS,fills[0])))
    money=tape.leg("trade",q,trigger,side,lo,hi,"immediate")
    return dict(out,end=money["trade_execution"],order=True,net=money["trade_net"],
                execution=money)


def play(date,time,role,min_reward_risk=None):
    path=next((p for p in tape.day_paths() if p.name==date),None)
    if path is None:raise ValueError(f"No built GC source for {date}")
    origin=pd.Timestamp(date+" "+time,tz="UTC").value
    return replay(context.load_day(path.resolve()),origin,load_policy(role),min_reward_risk)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("date")
    parser.add_argument("slot_utc")
    parser.add_argument("--role",choices=["selected","rich_active","rich_positive","geometry_active","geometry_positive"],default="selected")
    parser.add_argument("--min-reward-risk",type=float,choices=[0.,.5,1.])
    opt=parser.parse_args()
    # Convert unavailable values to JSON null, including unknown fill/exit states.
    result=play(opt.date,opt.slot_utc,opt.role,opt.min_reward_risk)
    print(pd.Series(result,dtype=object).to_json(force_ascii=False,indent=2,double_precision=8))


