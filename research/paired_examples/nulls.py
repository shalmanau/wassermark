"""Fresh unmarked tasks, and a real-text negative corpus outside this catalog."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import numpy as np
from scipy.stats import binomtest

from .code import L, P, assess, facts_from, key, possible, unrank
from .screen import render

GSM_SHA = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
KEYS = (631611,631612,631613)


def natural(file):
    raw = file.read_bytes()
    if sha256(raw).hexdigest() != GSM_SHA:
        raise ValueError("Unexpected GSM8K snapshot")
    for line in raw.splitlines():
        row = json.loads(line)
        yield row["question"]+"\n"+re.sub(r"<<[^<>]*>>", "", row["answer"].split("####")[0])


def uniform():
    rng = np.random.default_rng(631698)
    for d in range(3):
        for r in rng.integers(P, size=12000):
            yield render(d, unrank(int(r)))


def test_rows(rows, direct=False):
    fields = [key(i) for i in KEYS]
    n = eligible = 0
    hits = [0]*len(fields)
    for text in rows:
        n += 1
        tables = possible(facts_from(text))
        eligible += any(tables)
        if direct:
            assert sum(map(len,tables)) == 1
            assert max(s for row in tables for s in row.values()) == 6
        for i,k in enumerate(fields):
            a = assess(tables, k)
            assert not (a.p <= .01 and .001 < a.p) or not direct
            hits[i] += a.detected
    return dict(n=n, eligible=eligible, results=[
        dict(key=seed, false=count, rate=count/n, ci=list(binomtest(count,n).proportion_ci()),
             p_adjusted=min(1.,6*binomtest(count,n,.001,alternative="greater").pvalue))
        for seed,count in zip(KEYS,hits,strict=True)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gsm",type=Path)
    a = p.parse_args()
    result = dict(expected_uniform=L/P, gsm=test_rows(natural(a.gsm)), uniform=test_rows(uniform(), True))
    Path(__file__).with_name("nulls.json").write_text(json.dumps(result,indent=2)+"\n")
    for name in ("gsm", "uniform"):
        print(name, result[name]["eligible"], [q["false"] for q in result[name]["results"]])
