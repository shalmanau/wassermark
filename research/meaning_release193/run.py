"""Last independent two-load evaluation on the released code."""
import argparse
from pathlib import Path
from research.meaning_letters.run import width
from research.meaning_native.experiment import experiment
from research.meaning_precision.confirmation import messages
from wassermark.meaning_native import checked_write

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "source", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("start", type=int)
    p.set_defaults(cached=None, only=("raw0", "ru"), threads=1, drop=(), keep=True,
                   compact=False, simple=False)
    args = p.parse_args()
    args.stop = args.start + 10
    experiment(args, workload=messages, width=width, writer=checked_write)
