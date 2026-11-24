"""Replay the frozen XAUUSD player and its controls in causal order on a prepared market partition."""
import argparse
from pathlib import Path

from . import runner


def play(research, market_partition, output, cohort="new_dates"):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    runner.project_entries(research, market_partition, output)
    runner.project_protection(research, market_partition, output)
    runner.score(research, market_partition, output, cohort)
    return output/"score"/"accounts.csv"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("research", type=Path, help="Frozen model and protocol directory")
    parser.add_argument("market_partition", type=Path, help="Prepared year folder with events, episodes and bars")
    parser.add_argument("output", type=Path, help="New run directory")
    parser.add_argument("--cohort", default="new_dates", help="Report label; 'test' enforces the registered 111-date schedule")
    args=parser.parse_args()
    print(play(args.research,args.market_partition,args.output,args.cohort))
