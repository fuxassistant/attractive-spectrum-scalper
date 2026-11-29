"""A second, independently prequential reversal feature from last week's LSTM."""
import argparse
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from train import Data, EPOCHS, HERE, NS30M, SEED, binary_loss, fit_one
from network import BASE
from collect import auc


def prepare():
    torch.set_num_threads(2)
    data=Data()
    teacher=replace(BASE,name="teacher_october")
    source=[]
    prev=None
    for raw_date,next_date in [("2025-10-06","2025-10-13"),("2025-10-13","2025-10-20"),("2025-10-20","2025-10-27")]:
        a,b=np.searchsorted(data.date,[raw_date,next_date])
        stop=np.searchsorted(data.meta.signal_ns,data.meta.signal_ns.iloc[a]-NS30M)
        fold=dict(tag=raw_date,test_start=raw_date,fold_id=-3,train_stop=int(stop),test_start_idx=int(a),test_stop=int(b))
        prev=fit_one(data,teacher,fold,prev,SEED)
        source.append((fold,HERE/"runs"/teacher.name/raw_date))
    for fold in [data.inner,*data.folds]:
        source.append((fold,HERE/"runs"/"base"/fold["tag"]))
    risk=np.full(len(data.ids),np.nan,dtype=np.float32)
    cases=[];epochs=[]; last=None
    for fold,path in source:
        if not (path/"receipt.json").is_file():
            raise FileNotFoundError(path/"receipt.json")
        receipt=json.loads((path/"receipt.json").read_text())
        assert receipt["train_max_ns"]+NS30M<receipt["first_test_ns"]
        chosen=2 if last is None else min(EPOCHS,key=lambda ep:last["by_epoch"][str(ep)]["break_ll"])
        a,b=fold["test_start_idx"],fold["test_stop"]
        with np.load(path/"outputs.npz") as outputs:
            assert np.array_equal(outputs["origin_id"],data.ids[a:b])
            risk[a:b]=outputs["probs"][EPOCHS.index(chosen),:,0]
        y=data.targets[0][a:b].numpy()
        epochs.append(dict(fold=fold["tag"],selected_epoch=chosen,validation_fold=None if last is None else last["test_start"],
                           train_stop=fold["train_stop"],test_start_idx=a,test_stop=b,
                           nn_ll=binary_loss(y,risk[a:b]),tree_ll=binary_loss(y,data.external[a:b]),
                           nn_auc=auc(y,risk[a:b]),tree_auc=auc(y,data.external[a:b])))
        last=receipt
    pd.DataFrame({"origin_id":data.ids,"p_break_lstm":risk}).to_parquet(HERE/"own_break_teacher.parquet",index=False)
    pd.DataFrame(epochs).to_csv(HERE/"own_break_maturity.csv",index=False)
    external=np.arange(len(data.ids))>=data.folds[0]["test_start_idx"]
    y=data.targets[0].numpy()[external]
    print("temporal teacher",len(epochs),"blocks",np.isfinite(risk).sum(),"business signals with OOF scores;",
          "external AUC",auc(y,risk[external]),"tree",auc(y,data.external[external]))


if __name__=="__main__": prepare()
