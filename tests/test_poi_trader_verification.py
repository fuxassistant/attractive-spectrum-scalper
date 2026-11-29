"""Failures the evidence verifier must reject instead of publishing money."""
import pytest

from experiments.poi_trader_v1.verify import (
    assert_values, coin_distribution, independent_account, independent_summary,
)


def completed(net=1.,settled=10,ordinal=40):
    return dict(status='COMPLETE',net_per_oz=net,gross_per_oz=net+.3,
        net_pnl=100*net,gross_pnl=100*(net+.3),fee_per_oz=.3,
        holding_seconds=1.,settled_ns=settled,exit_source_ordinal=ordinal)


def censored():
    return dict(status='CENSORED',net_per_oz=None,gross_per_oz=None,
        net_pnl=None,gross_pnl=None,holding_seconds=None,settled_ns=None,
        censor_ns=10,censor_source_ordinal=31)


def offer(oid,at,ordinal):
    return dict(origin_id=oid,status='SIGNAL',side=1,decision_ns=at,decision_ordinal=ordinal)


def test_censored_trade_preserves_realized_prefix_but_no_full_total():
    actual=independent_summary([completed(2.),censored()],100)
    assert actual['orders']==2 and actual['complete']==1 and actual['censored']==1
    assert actual['realized_net_per_oz']==2.
    assert actual['total_net_per_oz'] is None and actual['total_net_usd'] is None
    assert not actual['fully_observed']


def test_fabricated_zero_for_unknown_trade_is_rejected():
    bad=censored();bad['net_per_oz']=0.
    with pytest.raises(AssertionError,match='fabricated net_per_oz'):
        independent_summary([bad],100)


def test_wrong_per_oz_to_position_money_conversion_is_rejected():
    bad=completed(1.5);bad['net_pnl']=1.5
    with pytest.raises(AssertionError,match='record.net_pnl'):
        independent_summary([bad],100)


def test_account_is_busy_until_unknown_is_observable_then_halts():
    rows=[offer('a',0,1),offer('b',5,20),offer('c',10,30),offer('d',10,31),offer('e',20,99)]
    result=independent_account(rows,{('a',1):censored()},'policy',0,100)
    assert [x['status'] for x in result['gates']]==['ACCEPTED','BUSY','BUSY','HALTED_UNKNOWN','HALTED_UNKNOWN']
    assert result['summary']['orders']==1 and result['summary']['halted']
    assert result['summary']['total_net_per_oz'] is None


def test_settlement_same_clock_requires_its_source_ordinal():
    rows=[offer('a',0,1),offer('b',10,39),offer('c',10,40)]
    lookup={('a',1):completed(settled=10,ordinal=40),('c',1):completed(settled=20,ordinal=60)}
    result=independent_account(rows,lookup,'policy',0,100)
    assert [x['status'] for x in result['gates']]==['ACCEPTED','BUSY','ACCEPTED']
    assert result['summary']['orders']==2


def test_one_unknown_coin_seed_suppresses_all_quantiles():
    result=coin_distribution([{'total_net_per_oz':1.},{'total_net_per_oz':None},{'total_net_per_oz':4.}])
    assert result==dict(complete=False,seeds=3,quantiles=None)


def test_integer_clock_cannot_silently_turn_into_float():
    with pytest.raises(AssertionError,match='integer mismatch'):
        assert_values({'decision_ns':1_000_000_000},{'decision_ns':1_000_000_000.})
