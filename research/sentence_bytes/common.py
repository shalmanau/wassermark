"""Frozen S12 inputs and profile parameters."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from time import process_time_ns

import numpy as np

from research.rewriting.editorial import rewritten
from research.sentence_payload.cli import _parts
from research.sentence_sync.transfer import source as transfer
from research.word_payload.pilot import source as sky
from wassermark.sentence_bytes import SentenceBytes
from wassermark.sentence_payload import segments
from wassermark.word_payload import Pair

NAMES = ("sky","birds","noise","faraday")
PROFILES = ("A","A5","B")
SEEDS = (2027,2039,2053)
FARADAY = ("77b08b173add7a36311cbf25b304625de123492ebaa38b41e80a163d16d9e1d8",
           "bba19c06557bd1eb64da0fb94e0890801d0f74442cf2c104dc4a4d701a2dfead")
FOLDER = Path(__file__).parent


def source(name):
    if name == "sky":
        return sky(),rewritten()
    if name == "faraday":
        p,q = (FOLDER/("faraday"+s+".json") for s in ("","_rewrite"))
        if tuple(sha256(f.read_bytes()).hexdigest() for f in (p,q)) != FARADAY:
            raise ValueError("the frozen example changed")
        rows = [[x if isinstance(x,Pair) else Pair(x,x) for x in row] for row in _parts(p)]
        alt = json.loads(q.read_text())
        if len(alt) != len(rows) or any(len(segments(s)) != 1 for s in alt):
            raise ValueError("unaligned rewrite")
        return rows,alt
    return transfer(name)


def key(seed):
    return np.random.default_rng([72819,seed]).bytes(44)


def reader(profile,k,alpha=.001):
    if profile not in PROFILES:
        raise ValueError("unknown S12 profile")
    return SentenceBytes(k,alpha=alpha,sync=profile=="B",symbol_bits=5 if profile=="A5" else 8)


def times(xs):
    if not xs:
        return None
    return dict(n=len(xs),median_us=median(xs),mean_us=mean(xs),
                p95_us=float(np.quantile(xs,.95)))


def cpu(call,*args,**kwargs):
    start = process_time_ns()
    result = call(*args,**kwargs)
    return result,(process_time_ns()-start)/1000


def random_cases(n,bits,seed):
    rng = np.random.default_rng([541241,seed,n,bits])
    return [int.from_bytes(rng.bytes(bits//8),"big") for _ in range(32)]


def dump(path,item):
    path.write_text(json.dumps(item,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
