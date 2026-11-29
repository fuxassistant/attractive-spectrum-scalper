import numpy as np
import pandas as pd

from experiments.poi_stall_transfer.parent import NS, native_exits, parent_signals


class Forecast:
    classes_ = ["stop","target"]

    def __init__(self, column, multiplier=1):
        self.column = column
        self.multiplier = multiplier

    def predict(self, features):
        assert list(features.columns)==["g_risk","g_score"]
        return self.multiplier*features[self.column].to_numpy()

    def predict_proba(self, features):
        return np.tile([.5,.5],(len(features),1))


def test_parent_ignores_future_outcomes_and_reserves_slot_for_losing_side_ties():
    columns = ["g_risk","g_score"]
    model = Forecast("g_score")
    fitted = (dict(model=Forecast("g_risk",0),features=columns,shift=0.),
              [(1,columns,model,model),(2,columns,model,model)])
    routes = pd.DataFrame({"decision_ns":np.array([0,0,900,900,3600,3600,4500,4500,9000])*NS,
                           "side":[1,-1]*4+[1],"g_risk":1,
                           "g_score":[1,1,5,5,1,1,.1,1,3],"future_cash":np.arange(9)})
    initial = parent_signals(routes,fitted)
    mutated = parent_signals(routes.assign(future_cash=-routes.future_cash),fitted)
    wanted=["decision_ns","width","side","score"]
    pd.testing.assert_frame_equal(initial[wanted],mutated[wanted])
    assert initial.decision_ns.to_list()==[0,4500*NS]
    assert initial.side.to_list()==[-1,-1]
    assert initial.width.to_list()==[1,1]


def test_order_stays_unknown_when_book_breaks_before_fill(tmp_path):
    q = tmp_path/"quotes.parquet"
    pd.DataFrame({"available_ns":[0,100000000,200000000],"bid_nano":[100*NS]*3,
                  "ask_nano":[101*NS]*3,"bid_size":1,"ask_size":1,
                  "valid":[True,False,True],"epoch":1}).to_parquet(q,index=False)
    picks = pd.DataFrame([dict(decision_ns=0,side=1,width=1,bid=100,ask=101,g_risk=1,
                               take=103,stop=99,wide_stop=98)])
    outputs=native_exits(picks,q)
    assert len(outputs)==1 and outputs.exit_kind.iat[0]=="unknown"
    assert outputs.entry_ns.iat[0]<0 and np.isnan(outputs.parent_cash.iat[0])
