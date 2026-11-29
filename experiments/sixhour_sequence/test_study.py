import numpy as np
from .dataset import stream_view, TapeFeatures


def fake_tape():
    ns=np.arange(1,12,dtype=np.int64)*10**9
    return TapeFeatures(ns,np.ones(11,dtype=int),np.ones(11,dtype=int)*66)


def test_future_mark_cannot_change_prefix_and_gap_resets_history():
    times=np.array([1,3,5,9],dtype=np.int64)*10**9
    prices=np.array([100.,101.,102.,120.])
    seg=np.array([1,1,2,2])
    meta=np.column_stack([np.ones(4),np.ones(4)])
    snap=stream_view(times,prices,seg,meta,6*10**9,2,105.,1,8,fake_tape())
    assert snap[1]==1
    truncated=stream_view(times[:3],prices[:3],seg[:3],meta[:3],6*10**9,2,105.,1,8,fake_tape())
    np.testing.assert_equal(snap[0],truncated[0])


def test_volume_and_flow_do_not_include_later_trades_or_left_boundary():
    t=fake_tape()
    count,vol,delta=t.flow(2*10**9,5*10**9)
    assert count==3 and vol==3 and delta==3


def test_unknown_open_position_blocks_day_and_idle_days_are_zero():
    import pandas as pd
    from .evaluate import select_account
    d=["2026-01-05","2026-01-06","2026-01-07"]
    x=pd.DataFrame({"day":[d[0],d[0],d[0],d[1]],"id":["a","b","c","d"],
                    "signal":[2,3,5,1],"end4":[5,4,-1,2],"pnl4":[1.,100.,np.nan,2.]})
    ledger,daily=select_account(x,d)
    assert list(ledger.id)==["a","c","d"]
    assert np.isnan(daily.loc[d[0],"cash"]) and daily.loc[d[2],"cash"]==0


def test_fold_embargo_and_left_padding():
    import pandas as pd
    import torch
    from .train import Lane,mature_window
    f=pd.DataFrame({"day":["2026-01-01","2026-01-02","2026-01-03"],"deadline":[42,100_000_000,87]})
    assert mature_window(f,200_000_000,"2026-01-03").tolist()==[0]
    model=Lane(3,"gru").eval()
    x=torch.zeros(2,5,3)
    x[:,3:,:]=torch.tensor([.1,0.,.5])
    x[1,:3,:]=996
    with torch.inference_mode(): out=model(x,torch.tensor([2,2]))
    torch.testing.assert_close(out[0],out[1])


def test_path_teacher_and_date_weighting():
    import pandas as pd
    from .paths_model import structural_payout,learning_weights
    f=pd.DataFrame(dict(id=list("abcde"),day=["a","a","a","b","b"],n=[1,2,3,1,2],
                        path_class=[0,1,2,3,7],remain=[4.]*5,spread=[.5]*5))
    terms=structural_payout(f)
    np.testing.assert_allclose(terms[0,0],[3.5,3.5,3.5])
    np.testing.assert_allclose(terms[0,2],[-2.,-4.,3.5])
    np.testing.assert_allclose(terms[0,7],[-2.,-4.,-8.])
    w=learning_weights(f,np.arange(len(f)),True)
    assert np.isclose(w[:3].sum(),w[3:].sum())
    assert np.isclose(w[0],w[1]+w[2])


def test_conditional_payoffs_cannot_read_current_or_future_labels():
    import pandas as pd
    from .paths_model import structural_payout,estimate
    f=pd.DataFrame(dict(n=[1,2,1,2],remain=[4.,2.,3.,4.],spread=[.5]*4,path_class=[0,1,7,2],
                        pnl2=[2.8,-2.1,-2.,-2.],pnl4=[2.8,1.5,-4.,-4.],pnl8=[2.8,1.5,-8.,4.]))
    probs=np.tile(np.arange(1.,9)/36,(len(f),1))
    history=np.array([0,1]);current=np.array([2,3])
    p,q=estimate(f,structural_payout(f),probs,history,current,True)
    poisoned=f.copy()
    poisoned.loc[current,["path_class","pnl2","pnl4","pnl8"]]=[1,9e5,-8e5,1e7]
    p2,q2=estimate(poisoned,structural_payout(poisoned),probs,history,current,True)
    np.testing.assert_array_equal(p,p2);np.testing.assert_array_equal(q,q2)


def test_equal_week_mass_and_huber_gradient():
    import pandas as pd
    import torch
    from .robust_train import calendar_weights,loss
    from .train import objective
    f=pd.DataFrame(dict(id=list("abcdef"),day=["2026-01-05","2026-01-05","2026-01-05",
                  "2026-01-06","2026-01-12","2026-01-12"],n=[1,2,3,1,1,2]))
    w=calendar_weights(f,np.arange(len(f)))
    assert np.isclose(w[:4].sum(),w[4:].sum()) and np.isclose(w[0],w[1]+w[2])
    pred=torch.zeros(3,7,requires_grad=True);y=torch.zeros_like(pred)
    y[1,4]=4.;y[2,4]=40.
    torch.testing.assert_close(loss(pred,y,torch.ones(3),False),objective(pred,y))
    grad=torch.autograd.grad(loss(pred,y,torch.ones(3),True),[pred])[0]
    assert grad[1,4]==grad[2,4]<0


def test_previous_six_weeks_and_activity_gate():
    import pandas as pd
    from .robust_policy import decide,windows
    dates=pd.DataFrame({"day":pd.bdate_range("2026-01-05",periods=35)})
    dates["week"]=dates.day.dt.to_period("W-SUN")
    h=pd.concat([dates.assign(rule="live",orders=3,cash=1.),
                 dates.assign(rule="rare",orders=1,cash=99.)])
    week=dates.week.iloc[-1]
    h.loc[h.week.eq(week),"cash"]=-9e9
    completed,sample=windows(h,week,dates)
    assert len(completed)==6 and not sample.week.eq(week).any()
    rules={"live":(4,None),"rare":(8,None)}
    picks,_=decide(sample,rules)
    assert picks=={"median":"live","lower":"live"}
    sample=sample.copy();sample.loc[sample.rule=="live","cash"]=np.nan
    picks,_=decide(sample,rules)
    assert picks=={"median":"wait","lower":"wait"}


def test_shadow_loss_is_known_before_two_sided_advantage():
    from types import SimpleNamespace
    import pandas as pd
    from .mirror_dataset import memory_for
    h=pd.DataFrame(dict(day=["2026-03-01"]*2,signal=[5,12],end4=[15,45],pnl4=[-4.,3.],
                        pair_pub=[35,60],away_pnl4=[17.,22.]))
    row=SimpleNamespace(signal=30,day="2026-03-01")
    a=memory_for(row,h)
    assert a["today_fade_n"]==1 and a["today_fade_mean"]==-4
    assert a["today_paired_n"]==0 and np.isnan(a["today_adv_mean"])
    row.signal=40
    b=memory_for(row,h)
    assert b["today_paired_n"]==1 and b["today_adv_mean"]==21


def test_differentiable_one_position_account_recursion():
    import torch
    from .direct_week import expected_account
    p=torch.tensor([[[.5,.3,.2],[.2,.4,.4],[.2,.5,.3]]],dtype=torch.float64)
    cash=torch.tensor([[[2.,-2.],[3.,-1.],[1.,2.]]],dtype=torch.float64)
    release=torch.tensor([[[2,3],[2,2],[3,3]]])
    active=torch.ones((1,3),dtype=torch.bool)
    logits=p.log().requires_grad_(True)
    out=expected_account(logits.softmax(-1),active,cash,release)
    torch.testing.assert_close(out,torch.tensor([[1.48,1.54]],dtype=torch.float64))
    grad=torch.autograd.grad(out[0,0],logits)[0]
    eps=1e-5
    up,down=logits.detach().clone(),logits.detach().clone()
    up[0,0,1]+=eps;down[0,0,1]-=eps
    diff=(expected_account(up.softmax(-1),active,cash,release)-expected_account(down.softmax(-1),active,cash,release))/(2*eps)
    torch.testing.assert_close(grad[0,0,1],diff[0,0])


def test_post_contact_order_is_distinct_from_midpoint_race_and_rejects_gaps():
    from .touch_paths import first_contact,race
    t=1_000_000_000+np.arange(8,dtype=np.int64)*100_000_000
    mid=np.array([100.,100.,100.4,101.,101.,100.4,99.,99.])
    b=np.rint(10*mid-2).astype(np.int32)
    a=b+4
    seg=np.ones(len(t),dtype=np.int32)
    data=(t,t,b,a,seg)
    assert first_contact(t,mid,seg,0,7,101.5)==3
    code,cross,end,long,short=race(data,mid,0,t[0],t[6],1,100.,1.)
    assert (code,cross,end)==(1,t[3],t[4])
    np.testing.assert_allclose([long,short],[.6,-1.4])
    reverse=race(data,mid,0,t[0],t[6],-1,100.,1.)
    assert reverse[0]==2
    np.testing.assert_allclose(reverse[3:],[short,long])
    seg[2:]=2
    assert first_contact(t,mid,seg,0,7,101.5)==-2
    assert race(data,mid,0,t[0],t[6],1,100.,1.)[0]==-1


def test_macro_flatten_preserves_orders_already_sent_and_checks_blackout_at_signal():
    from types import SimpleNamespace
    from .macro_compute import apply_guard,NS,LAT
    t=NS+np.arange(60,dtype=np.int64)*LAT
    b=np.arange(1000,1060,dtype=np.int32);a=b+4
    data=t,t,b,a,np.ones(60,dtype=np.int32)
    event=int(t[35]);guard=event-NS
    row=SimpleNamespace(signal=int(t[5]),deadline=int(t[55]),side=1,base=99.,base_end=int(t[50]),
                        system="hold3",kind4=1,touch_signal=int(t[18]),pnl4=1.7,end4=int(t[19]))
    keep,pnl,finish,action=apply_guard(data,row,[event],"flatten1s")
    assert action=="flatten_open" and keep and finish==guard+LAT
    i=np.searchsorted(t,row.signal+LAT);j=np.searchsorted(t,guard+LAT)
    assert pnl==(b[j]-a[i])/10.
    row.base_end=guard+LAT-1
    assert apply_guard(data,row,[event],"flatten1s")== (True,99.,row.base_end,"untouched")
    assert apply_guard(data,row,[event],"no_extension")== (True,row.pnl4,row.end4,"close_instead_of_extension")
    row.signal=guard
    assert apply_guard(data,row,[event],"flatten1s")[0] is False


def test_reopen_uses_completed_seconds_and_resets_on_unsupported_quotes():
    from .macro_reopen import reopen_clock,NS,LAT
    t=NS+np.arange(6400,dtype=np.int64)*LAT
    event=t[6100]
    bid=np.full(len(t),1000,dtype=np.int32);ask=bid+2
    ask[(t>=event)&(t<event+2*NS)]+=10
    seg=np.ones(len(t),dtype=np.int32)
    state=reopen_clock((t,t,bid,ask,seg),event,event+15*NS)["spread_range5"]
    assert state["ready"] and state["resume_ns"]==event+7*NS
    seg[(t>=event+3*NS+5*LAT)&(t<event+4*NS+LAT)]=-1
    seg[t>=event+4*NS+LAT]=3
    state=reopen_clock((t,t,bid,ask,seg),event,event+15*NS)["spread_range5"]
    assert state["ready"] and state["gap_before_decision"] and state["resume_ns"]==event+10*NS


def test_poi_risk_actual_order_separates_known_spread_from_later_maximum():
    from .poi_quote_risk_data import record, NS, LAT
    t=NS+np.arange(300,dtype=np.int64)*LAT
    b=np.full(300,1000,dtype=np.int32)
    a=b+2
    seg=np.ones(len(t),dtype=np.int32)
    i=150
    a[i]=1004
    b[i+1],a[i+1]=999,1005
    b[i+2],a[i+2]=998,1003
    a[i+20]=1030
    s=record((t,t,b,a,seg),t[i],1)
    z=record((t,t,b,a,seg),t[i],-1)
    np.testing.assert_allclose([s["spread_now"],s["fill_spread"],s["actual_roundtrip"],z["actual_roundtrip"]],
                               [.4,.6,.7,.4])
    np.testing.assert_allclose([s["pre_max_spread"],s["post_max_100ms_roundtrip_loss"]],[.2,3.])
    seg[i+1:]=2
    unknown=record((t,t,b,a,seg),t[i],1)
    assert unknown["prefix_ok"] and not unknown["suffix_ok"] and np.isnan(unknown["actual_roundtrip"])


def test_passage_observes_second_boundary_and_censors_short_scheduled_time():
    from types import SimpleNamespace
    from .poi_passage_data import RADII, first_sides, cutoffs, NS
    t=NS*(np.arange(11,dtype=np.int64)+1)
    mid=np.array([100.,101.,103.,98.,97.,105.,101.,95.,96.,100.,101.])
    seg=np.ones(len(t),dtype=np.int32)
    hits=first_sides(t,mid,seg,0,len(t),1,RADII)
    np.testing.assert_equal(hits,np.array([[t[1],t[3]],[t[2],t[4]],[t[5],t[7]]]))
    seg[4:]=2
    incomplete=first_sides(t,mid,seg,0,len(t),1,RADII)
    np.testing.assert_equal(incomplete,np.array([[t[1],t[3]],[t[2],-1],[-1,-1]]))
    r=SimpleNamespace(signal=NS,deadline=35*NS)
    clocks={name:(end,ok,capped) for name,end,ok,capped in cutoffs(r,(t,np.arange(1,12)))}
    assert clocks["sec30"]==(31*NS,True,False)
    assert clocks["sec120"]==(35*NS-1,False,True)
    assert clocks["brick6"]==(t[6],True,False)
    assert clocks["brick12"]==(35*NS-1,True,True)


def test_payable_boundary_can_reverse_the_midpoint_order():
    from .poi_passage_data import first_sides
    from .poi_passage_sides import best_sides
    t=np.arange(4,dtype=np.int64)*100_000_000
    bid=np.array([998,1008,985,1011],dtype=np.int32)
    ask=bid+4
    seg=np.ones(len(t),dtype=np.int32)
    level=np.array([1.])
    mid=first_sides(t,(bid+ask)/20.,seg,0,len(t),1,level)
    executable=best_sides(t,bid,ask,seg,0,len(t),1,level)
    np.testing.assert_equal(mid[0],[t[1],t[2]])
    np.testing.assert_equal(executable[0],[t[3],t[2]])


def test_range_pair_keeps_residual_and_receives_limit_fill_in_cancel_window():
    from .poi_range_pair import market_cycle, resting_cycle, NS, LAT
    t=NS+np.arange(35,dtype=np.int64)*LAT
    b=np.full(len(t),998,dtype=np.int32);a=b+4
    b[5],a[5]=966,970
    b[6],a[6]=968,972
    b[12],a[12]=1030,1034
    b[13],a[13]=1027,1031
    seg=np.ones(len(t),dtype=np.int32)
    native=(t,t,b,a,seg)
    outcome=market_cycle(native,t[1],t[20],970,1030)
    assert outcome[:5]==(2,t[13],t[6],t[13],1)
    np.testing.assert_allclose(outcome[5:],[97.2,102.7,5.5])
    buy=t[8];late_sell=t[20]+LAT//2
    through=(np.array([buy,late_sell]),np.array([969,1031]),np.array([65,66],dtype=np.uint8))
    limit=resting_cycle(native,through,t[1],t[20],970,1030)
    assert limit[:5]==(2,late_sell,buy,late_sell,1)
    np.testing.assert_allclose(limit[5:],[97.,103.,6.])
    after_cancel=(np.array([buy,t[21]+1]),through[1],through[2])
    single=resting_cycle(native,after_cancel,t[1],t[20],970,1030)
    assert single[:5]==(1,t[22],buy,t[22],1)
    np.testing.assert_allclose(single[5:],[97.,99.8,2.8])


def test_structural_stop_is_allowed_to_close_future_winning_pair():
    from types import SimpleNamespace
    from .poi_range_invalidation import adjusted, LAT
    t=1_000_000_000+np.arange(20,dtype=np.int64)*LAT
    bid=np.full(20,970,dtype=np.int32);ask=bid+4
    bid[5:7]=[940,930];ask[5:7]=[944,934]
    source=(t,t,bid,ask,np.ones(20,dtype=np.int32))
    r=SimpleNamespace(status=2,endX=t[15],pnlX=6.,entry=t[3],side=1,expiry=t[18],
                      method="market",exit=t[15],lower=97.,upper=103.,opening=97.)
    status,end,cash,why,trigger=adjusted(source,r,1)
    assert (status,end,why,trigger)==(3,t[6],"outside",t[5])
    np.testing.assert_allclose(cash,-4.)
    r.method="fifo";r.exit=r.endX=t[5]+LAT//2
    assert adjusted(source,r,1)==(2,r.endX,6.,"other_filled_during_cancel",t[5])


def test_range_publication_excludes_tied_prints_and_later_depth_mutations():
    from .poi_range_prints import evidence
    from .poi_range_depth import depths
    import pandas as pd
    ts=np.array([10,20,30,40,50],dtype=np.int64)
    price=np.array([97.,103.,97.,97.,103.])
    size=np.array([3,2,500,700,900],dtype=np.int64)
    side=np.array([65,66,65,65,66],dtype=np.uint8)
    seen,x=evidence((ts,price,size,side),30,97.,103.)
    assert seen==20 and x["p5_imbalance"]==.2
    # Two resting orders at the lower edge, one at the upper, followed by a
    # post-publication replacement that raises lower-side size by 497 contracts.
    feed=dict(ts=ts,action=np.array(list(b"AAAMA"),dtype=np.uint8),
              side=np.array(list(b"BABBA"),dtype=np.uint8),price=(price*1e9).astype(np.int64),
              size=np.array([3,2,4,500,900],dtype=np.int64),
              order_id=np.array([1,2,3,1,4],dtype=np.int64),flags=np.full(5,128,dtype=np.uint8))
    g=pd.DataFrame(dict(id=["before","after"],signal=[30,40],lower=[97.,97.],upper=[103.,103.]))
    result=depths(feed,g,True)
    np.testing.assert_array_equal(result.bid_queue,[7,504])
    np.testing.assert_array_equal(result.ask_queue,[2,2])


def test_joint_slot_reserves_unfilled_pair_and_censors_after_unknown():
    import pandas as pd
    from .poi_range_phase import play
    date="2026-05-01"
    rows=[("empty","pair",1,11,0.,-1,0),("phase_skipped","phase",3,5,3.,4,1),
          ("phase_kept","phase",12,14,2.,13,1),("unresolved","pair",15,-1,np.nan,-1,-1),
          ("hidden","phase",18,22,7.,19,1)]
    f=pd.DataFrame(rows,columns=["id","kind","signal","end","cash","entry","status"]).assign(day=date)
    accepted,daily=play(f,[date],"first")
    assert accepted.id.tolist()==["empty","phase_kept","unresolved"]
    assert daily.phase.iat[0]==1 and daily.pair_first.iat[0]==0 and np.isnan(daily.cash.iat[0])
