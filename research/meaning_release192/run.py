"""Write the same five messages with the bounded release check."""
import argparse
from pathlib import Path

from research.meaning_letters.run import width
from research.meaning_native.experiment import experiment
from research.meaning_precision.confirmation import messages
from wassermark.meaning_native import checked_write

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "source", "cached", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=40)
    p.set_defaults(only=None, threads=1, drop=(), keep=True, compact=False, simple=False)
    experiment(p.parse_args(), workload=messages, width=width, writer=checked_write)
