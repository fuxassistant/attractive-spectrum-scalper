"""Can the player choose a wider working range and confirmation/target jointly?"""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from . import context,engine
from .engine import OUT

def run():
    names=["adjacent","band300","band900"]
    menu=["confirm22","center12","far22"]
    cash_tables=[]
    for root in [context.ROOT,OUT/"feb_days"]:
        for path in sorted(root.iterdir()):
            if not (path/"features.parquet").is_file(): continue
            d=context.load_day(path.resolve())
            # Reconstruct centers from actual centers. 900-s exact center read with its mask.
            cols=["vwap_exact_300s_center","vwap_exact_900s_center"]
            f=pd.read_parquet(path/"features.parquet",columns=["t_ns",*cols,*[c+"__known" for c in cols]])
            assert np.array_equal(f.t_ns,d["t_ns"])
            anchor_frame=None
            for family in names:
                s=d.copy()
                if family!="adjacent":
                    w=family[4:]
                    x=d["x"]
                    sigma=.1*x[:,context.FEATURES.index(f"vwap_exact_{w}s_sigma_ticks")]
                    ready=x[:,context.FEATURES.index(f"vwap_exact_{w}s_sigma_ticks__known")]>0
                    key=f"vwap_exact_{w}s_center"
                    ok=d["inside"] & ready & f[key+"__known"].to_numpy() & (sigma>0)
                    mu=f[key].to_numpy()
                    s["B"]=np.where(ok,mu-sigma,np.nan)
                    s["C"]=np.where(ok,mu+sigma,np.nan)
                a,y,_=engine.run_day(s,path.name,features=context.FEATURES if family=="adjacent" else ())
                if anchor_frame is None:
                    anchor_frame=a[a.eligible].set_index("anchor_ns").copy()
                support=a.set_index("anchor_ns").eligible.reindex(anchor_frame.index)
                anchor_frame["ok_"+family]=support
                for arm in menu:
                    anchor_frame[family+"_"+arm]=y[y.rule==arm].set_index("anchor_ns").net.reindex(anchor_frame.index)
            cash_tables.append(anchor_frame)
    frame=pd.concat(cash_tables)
    arms=[n+"_"+a for n in names for a in menu]
    legal=np.repeat(frame[["ok_"+n for n in names]].to_numpy(),len(menu),axis=1)
    cash=frame[arms].to_numpy()
    x=frame[context.FEATURES].to_numpy()
    fit=frame.date.between("2026-08-20","2026-08-25").to_numpy()
    p=np.full(cash.shape,-np.inf)
    fixed=np.full(cash.shape,-np.inf)
    for j in range(len(arms)):
        ok=fit & legal[:,j] & np.isfinite(cash[:,j])
        model=ExtraTreesRegressor(n_estimators=16,min_samples_leaf=24,max_depth=4,random_state=507)
        model.fit(x[ok],cash[ok,j])
        p[legal[:,j],j]=model.predict(x[legal[:,j]])
        fixed[legal[:,j],j]=cash[ok,j].mean()
    common=np.isfinite(cash).all(1)
    result=[]
    for name,sel in [("conditional",p.argmax(1)),("static_prior",fixed.argmax(1)),("adjacent_confirm",np.zeros(len(p),int)),
                     ("conditional_positive",np.where(p.max(1)>0,p.argmax(1),-1))]:
        pnl=np.where(sel>=0,cash[np.arange(len(sel)),sel],0.)
        for period,mask in [("aug",frame.date>="2026-08-27"),("feb",frame.date<"2026-03")]:
            result.append(dict(period=period,name=name,slots=mask.sum(),unknown=(mask&~np.isfinite(pnl)).sum(),
                        net=np.nansum(pnl[mask]),wider=(mask&(sel>=len(menu))).sum(),wait=(mask&(sel<0)).sum(),
                        common_count=(mask&common).sum(),common_cash=pnl[mask&common].sum(),
                        delta_on_common=(pnl-cash[:,0])[mask&common].sum()))
        frame[name+"_choice"]=np.where(sel>=0,np.array(arms)[sel],"WAIT")
    pd.DataFrame(result).to_csv(OUT/"choose_walls.csv",index=False)
    frame[["date",*arms,*["ok_"+n for n in names],*[k for k in frame if k.endswith("_choice")]]].to_parquet(OUT/"choose_walls.parquet")

if __name__=="__main__": run()
