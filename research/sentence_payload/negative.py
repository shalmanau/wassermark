"""Reuse the frozen HC3 corpus and matching B6 test routines."""
import argparse
from pathlib import Path
from research.syndrome_words.negative import run
from wassermark.sentence_payload import SentencePayload, WIDTHS

CONFIG = [("s9",mode,a) for mode,a in WIDTHS]


def reader(name,mode,alpha,key):
    assert name=="s9"
    return SentencePayload(key[:38], protection=mode, alpha=alpha)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()),configs=CONFIG,make_reader=reader)
