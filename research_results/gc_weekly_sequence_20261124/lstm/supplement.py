"""Use the additional approved CPU pair on distinct, persisted controls."""
from pipeline import HERE, run, wait_for


if __name__=="__main__":
    run("train.py","--configs","rolling4","--threads","2")
    wait_for(HERE/"runs"/"base"/"2026-08-31"/"receipt.json")
    run("negative_control.py")
    run("own_teacher.py")
    for name in ["side_cash","side_geometry","two_layers","low_lr","own_break","seed2","seed2_no_break"]:
        run("train.py","--configs",name,"--threads","2")
