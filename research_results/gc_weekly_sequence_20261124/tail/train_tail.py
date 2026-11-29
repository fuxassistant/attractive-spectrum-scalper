from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'action_gradient'))
from train import CONFIGS,Market,run


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    market=Market()
    for seed in (2411,6112):
        for share in (.25,1.):
            key=f'tail{int(share*100)}_{seed}'
            CONFIGS[key]=('policy',.5,1.5,seed)
            run(key,market,HERE/'models',tail_share=share)


if __name__=='__main__':main()
