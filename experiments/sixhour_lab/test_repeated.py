import numpy as np
import pandas as pd
from .repeated import shadow_features


def test_shadow_requires_both_closed_and_ignores_overlapping_examples():
    t=1_700_000_000_000_000_000
    f=pd.DataFrame(dict(id=list("abcd"),ns=t+np.array([1,5,9,10]),
        fade=[2.,100.,1.,-1.],push=[-1.,-100.,2.,1.],
        fade_end=t+np.array([7,6,15,14]),push_end=t+np.array([9,6,17,16])))
    x=shadow_features(f,"a_")
    assert x.a_fast_side.tolist()==[0.,0.,0.,.5]
