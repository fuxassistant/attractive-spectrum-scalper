"""Available-second state of a GC futures corridor between adjacent named VWAP references."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("data/derived/feature_week_v2/final_parallel2/days")
DATES = sorted(p.name for p in ROOT.iterdir() if (p/"features.parquet").is_file())
NS = 10**9
TICK = .1
LANDMARKS = ("vwap300_minus_sigma","vwap300","vwap300_plus_sigma","vwap900")
GEOMETRY = ["width_ticks","position","gap_low_ticks","gap_high_ticks","spread_over_width",
            "age_from_midnight_sin","age_from_midnight_cos"] + [
            f"{wall}_{i}" for wall in ("lower_id","upper_id") for i in range(4)]
MOTION = ["displacement_15s","path_15s","efficiency_15s","displacement_60s","path_60s","efficiency_60s","spread_ticks"]
VWAP = [f"vwap_exact_{w}s_{k}" for w in (60,300,900) for k in
        ("z","center_change_5s_ticks","sigma_ticks","sigma_change_5s_ticks","z_change_price_part_5s","volume_rate")]
FLOW = ["imbalance_l1","depth_bid_4","depth_ask_4","trade_buy_5s","trade_sell_5s","activity_30s_unknown_fraction",
        "activity_30s_observed_imbalance","add_bid_5s","remove_bid_5s","add_ask_5s","remove_ask_5s"]
FFT = ["fft_mid_change_32s_entropy","fft_mid_change_32s_period4_8_fraction","fft_total_trade_64s_entropy",
       "fft_observed_signed_trade_64s_entropy"]
HISTORY = ["displacement_15s","vwap_exact_60s_z","vwap_exact_300s_z","vwap_exact_900s_z",
           "activity_30s_observed_imbalance","imbalance_l1"]
LAGS = (5,15,30)
def with_masks(names):
    return [v for n in names for v in (n,n+"__known")]

GROUPS = dict(geometry=GEOMETRY+with_masks(MOTION),vwap=with_masks(VWAP),flow=with_masks(FLOW),fft=with_masks(FFT),
              sequence=with_masks([f"{n}_lag{k}" for k in LAGS for n in HISTORY]))
FEATURES = sum(GROUPS.values(),[])
WALL_COLUMNS = ["vwap_exact_300s_lower1","vwap_exact_300s_center","vwap_exact_300s_upper1","vwap_exact_900s_center"]


def bracket(mid,walls,ok):
    """Choose the closest reference at/below mid, then the nearest strictly above mid."""
    lower_candidate=np.where(walls<=mid[:,None],walls,-np.inf)
    upper_candidate=np.where(walls>mid[:,None],walls,np.inf)
    b=lower_candidate.argmax(axis=1)
    c=upper_candidate.argmin(axis=1)
    rows=np.arange(len(mid))
    lo=lower_candidate[rows,b]
    hi=upper_candidate[rows,c]
    good=ok&np.isfinite(lo)&np.isfinite(hi)&(hi>lo)
    return np.where(good,lo,np.nan),np.where(good,hi,np.nan),np.where(good,b,-1),np.where(good,c,-1)


def build(f,q):
    t=f.t_ns.to_numpy()
    epoch=f.epoch.to_numpy()
    if not np.array_equal(t,q.t_ns) or not np.array_equal(epoch,q.epoch) or not np.all(np.diff(t)>0):
        raise ValueError("Nonmatching input clocks/epochs")
    mid=q.mid.to_numpy()
    bid=q.bid.to_numpy()
    ask=q.ask.to_numpy()
    def available(s):
        return s.gt(0).to_numpy() & s.lt(t+NS).to_numpy()
    quote_valid=(q.valid&q.book_valid&q.fresh_2s&q.decision_open).to_numpy() & available(q.available_ns)
    quote_valid &= np.isfinite(mid)&np.isfinite(bid)&np.isfinite(ask)&(bid>0)&(ask>=bid)
    features_valid=f.admissible.to_numpy() & available(f.available_ns)
    source_valid=features_valid & quote_valid
    wall_values=f[WALL_COLUMNS].to_numpy()
    wall_ok=source_valid & f[[k+"__known" for k in WALL_COLUMNS]].all(axis=1).to_numpy() & np.isfinite(wall_values).all(axis=1)
    B,C,b,c=bracket(mid,wall_values,wall_ok)
    inside=np.isfinite(B)
    w=np.where(inside,C-B,1.)
    sod=t//NS%86400
    value=dict(width_ticks=w/TICK,position=(mid-B)/w,gap_low_ticks=(mid-B)/TICK,gap_high_ticks=(C-mid)/TICK,
               spread_over_width=(ask-bid)/w,age_from_midnight_sin=np.sin(sod*2*np.pi/86400),
               age_from_midnight_cos=np.cos(sod*2*np.pi/86400))
    for wall,code in (("lower_id",b),("upper_id",c)):
        for i in range(4):
            value[f"{wall}_{i}"]=code==i
    value["width_ticks"]=np.where(inside,value["width_ticks"],0.)
    for n in MOTION+VWAP+FLOW+FFT:
        a=f[n].to_numpy()
        good=features_valid & f[n+"__known"].to_numpy() & np.isfinite(a)
        value[n]=np.where(good,a,0.)
        value[n+"__known"]=good
    # Sequence steps are actual second offsets within a continuous observed epoch.
    # A reset or missing quote in the interval invalidates every affected lag.
    jump=np.r_[False,(np.diff(t)!=NS)|(epoch[1:]!=epoch[:-1])]
    run=(jump|~source_valid).cumsum()
    for k in LAGS:
        same=np.zeros(len(t),bool)
        same[k:]=(run[k:]==run[:-k])&source_valid[:-k]&source_valid[k:]
        for n in HISTORY:
            known=same & np.roll(value[n+"__known"],k)
            name=f"{n}_lag{k}"
            value[name]=np.where(known,np.roll(value[n],k),0.)
            value[name+"__known"]=known
    x=np.column_stack([np.nan_to_num(value[k]) for k in FEATURES]).astype("float32")
    assert np.isfinite(x).all()
    return dict(t_ns=t,decision_ns=t+NS-1,epoch=epoch,valid=source_valid,quote_valid=quote_valid,mid=mid,bid=bid,ask=ask,
                B=B,C=C,b_id=b,c_id=c,wall_known=wall_ok,inside=inside,x=x)


def load_day(date):
    path=ROOT/str(date)
    feat=list(dict.fromkeys(MOTION+VWAP+FLOW+FFT+WALL_COLUMNS))
    f=pd.read_parquet(path/"features.parquet",columns=["t_ns","epoch","admissible","available_ns",*with_masks(feat)])
    q=pd.read_parquet(path/"fast.parquet",columns=["t_ns","epoch","valid","book_valid","fresh_2s","decision_open","available_ns","bid","ask","mid"])
    return build(f,q)


def anchor_frame(date,day):
    start=pd.Timestamp(date,tz="UTC").value
    idx=np.flatnonzero((day["t_ns"]%(NS*540)==0) & (day["t_ns"]>=start) & (day["t_ns"]<start+86400*NS))
    df=pd.DataFrame(day["x"][idx],columns=FEATURES)
    for k in ("t_ns","decision_ns","b_id","c_id","B","C","inside","valid","wall_known"):
        df[k]=day[k][idx]
    df["date"]=str(date)
    df["pair_id"]=np.where(df.inside,4*df.b_id+df.c_id,-1)
    return df


def inventory():
    root=Path("research_results/landmark_rules_v1")
    root.mkdir(exist_ok=True,parents=True)
    tables=[]
    for date in DATES:
        d=load_day(date)
        a=anchor_frame(date,d)
        tables.append(dict(date=date,seconds=len(d["x"]),fresh=int(d["quote_valid"].sum()),supported=int(d["valid"].sum()),
                           exact_walls=int(d["wall_known"].sum()),slots=160,anchor_rows_available=len(a),slotted_inside=int(a.inside.sum()),
                           slots_known_references=int(a.wall_known.sum())))
    pd.DataFrame(tables).to_csv(root/"input_coverage.csv",index=False)
    names=pq.read_schema(ROOT/DATES[-1]/"features.parquet").names
    vals=[k for k in names if k+"__known" in names]
    (root/"state_inventory.json").write_text(json.dumps(dict(feature_values=len(vals),
        trade_exact_vwap=sum(k.startswith("vwap_exact_") for k in vals),proxy_vwap=sum(k.startswith("vwap_proxy_") for k in vals),
        fft=sum(k.startswith("fft_") for k in vals),input_groups=GROUPS,landmarks=LANDMARKS,dates=DATES),indent=2))

if __name__=="__main__":
    inventory()

