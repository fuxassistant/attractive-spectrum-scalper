"""Score a complete four-week weight set sequentially, without an idle ML process."""
import argparse
from . import actor,continuous,threshold_audit,weight_comparison


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cost",required=True,type=float)
    p.add_argument("--seed",type=int,default=31)
    p.add_argument("--source-dir")
    p.add_argument("--cache-dir")
    p.add_argument("--tag")
    p.add_argument("--compare-old")
    p.add_argument("--training-encoder",action="store_true")
    a=p.parse_args()
    actor.run(a.cost,True,a.seed,a.source_dir,a.cache_dir,a.tag,a.training_encoder)
    threshold_audit.run(a.cost,a.seed,a.tag)
    continuous.run(a.cost,a.seed,a.source_dir,a.cache_dir,a.tag,a.training_encoder)
    if a.compare_old:weight_comparison.run(a.compare_old,a.tag)


if __name__=="__main__":main()
