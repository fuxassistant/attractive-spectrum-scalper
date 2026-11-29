from experiments.poi_trader_v1.portfolio import replay, chosen_side

NS=10**9

def signal(n,t,side=1):
    return dict(origin_id=str(n),decision_ns=t*NS,decision_ordinal=n,status='SIGNAL',side=side)

def complete(exit_t,pnl=1):
    return dict(status='COMPLETE',settled_ns=exit_t*NS,net_per_oz=pnl,holding_seconds=10)

def test_busy_and_cooldown_are_based_on_known_settlement_not_candidate_frequency():
    rows=[signal(1,0),signal(2,5),signal(3,15),signal(4,40)]
    outcomes={(str(n),1):complete(t) for n,t in [(1,10),(2,12),(3,20),(4,50)]}
    result=replay(rows,outcomes)
    assert [g['status'] for g in result['gates']]==['ACCEPTED','BUSY','COOLDOWN','ACCEPTED']
    assert result['summary']['complete']==2

def test_unknown_position_stays_in_account_and_pnl_is_unknown():
    rows=[signal(1,0),signal(2,5),signal(3,50)]
    outcomes={('1',1):dict(status='CENSORED',settled_ns=None,censor_ns=10*NS,
                           net_per_oz=None,holding_seconds=None)}
    result=replay(rows,outcomes)
    assert [g['status'] for g in result['gates']]==['ACCEPTED','BUSY','HALTED_UNKNOWN']
    assert result['summary']['total_net_per_oz'] is None
    assert result['summary']['censored']==1

def test_empty_order_resolves_but_is_not_a_zero_profit_trade():
    r=replay([signal(1,0)],{('1',1):dict(status='EMPTY',settled_ns=2*NS,net_per_oz=None,holding_seconds=None)})
    assert r['summary']['empty']==1 and r['summary']['complete']==0
    assert r['summary']['win_fraction'] is None

def test_coin_is_stable_per_identity_and_independent_of_other_decisions():
    r=signal(1,0)
    assert chosen_side(r,'coin',7)==chosen_side({**r,'decision_ns':10},'coin',7)
    assert set(chosen_side(r,'coin',s) for s in range(99))=={-1,1}

def test_profit_magnitude_never_changes_activity():
    rows=[signal(1,0),signal(2,40)]
    a=replay(rows,{('1',1):complete(10,1000),('2',1):complete(50,-1000)})
    b=replay(rows,{('1',1):complete(10,-1000),('2',1):complete(50,1000)})
    assert a['gates']==b['gates']


def test_later_same_clock_settlement_or_censor_is_not_known_early():
    rows=[signal(1,0),signal(2,10),signal(3,10)]
    rows[1]['decision_ordinal']=4;rows[2]['decision_ordinal']=8
    result=replay(rows,{('1',1):{**complete(10),'exit_source_ordinal':6}})
    assert [g['status'] for g in result['gates']]==['ACCEPTED','BUSY','COOLDOWN']
    result=replay(rows,{('1',1):dict(status='CENSORED',settled_ns=None,censor_ns=10*NS,
        censor_source_ordinal=6,net_per_oz=None,holding_seconds=None)})
    assert [g['status'] for g in result['gates']]==['ACCEPTED','BUSY','HALTED_UNKNOWN']
