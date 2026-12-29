"""Exploratory S46-D on the S38-G numeric joint reader, no new generation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from research.payload_boundary.boundary import BoundaryPayload
from research.payload_boundary.reader import layout, secret
from wassermark.prose_payload import select
from wassermark.score_powers import PowerLaw, _EPS, _MAX_WORK, _TRIM, _joint_sf
from wassermark.walsh_clock import Decoding, WEIGHTS, decide, scores
from wassermark.walsh_local import cell
from wassermark.wordcode import MIN_WORDS, words

from .archive import HERE, prior
from .reader import ALPHAS
from .train import forecast, tokenizer

HIGH = int(WEIGHTS[-1])


class Difference:
    """Distribution of k positive minus j negative W scores under a fixed message."""
    def __init__(self):
        self.pos = PowerLaw(WEIGHTS)
        self.neg = PowerLaw(HIGH-WEIGHTS)

    def sf(self, k, j, s):
        if min(k, j) < 0:
            raise ValueError("invalid counts")
        if not j:
            return self.pos.sf(k,s)
        if not k:
            return self.neg.sf(j,s+HIGH*j)
        if s <= -HIGH*j:
            return 1.
        if s > HIGH*k:
            return 0.
        # Same outward correction as score_powers.PowerLaw.bounds, with
        # independent distributions on either side of the final convolution.
        with self.pos._lock:
            a = self.pos._row(k)
        with self.neg._lock:
            b = self.neg._row(j)
        offset = s + HIGH*j - a.start - b.start
        if offset <= 0:
            return 1.
        discarded = 5*(k+j-1)*_TRIM
        if offset >= len(a.mass)+len(b.mass)-1:
            return min(discarded,1.)
        p = _joint_sf(a,b,offset)
        if k+j <= 10:
            return p
        depth = a.depth+b.depth+len(a.mass)+len(b.mass)+2*min(len(a.mass),len(b.mass))+4
        if depth > _MAX_WORK:
            raise OverflowError("tail outside certified arithmetic range")
        q = math.nextafter(p/(1.-depth*_EPS), math.inf)
        return min(1., math.nextafter(q+discarded, math.inf))


def candidates(profile, table, text, law):
    x = layout(profile.local.tok,text)
    if x.wc < MIN_WORDS:
        raise ValueError("S38-G protocol requires ordinary answers with eight or more words")
    terms = words(text)
    observed = [pair for pair,h in zip(x.events,x.head,strict=True) if h]
    full = {cell(a,t):1 for a,t in observed}
    positive,negative = {}, {}
    for i, (a,t) in enumerate(observed,1):
        m = forecast(table,terms,i)[1]
        if m != t:
            positive[cell(a,t)] = 1
            if m is not None:
                negative[cell(a,m)] = 1
    assert not positive.keys() & negative.keys()
    k,j = len(positive),len(negative)
    # Do not change the competing presence-only branch from S38-H.
    from scipy.special import gammaincc
    total = -math.fsum(math.log1p(-profile.local.uniform(a,i)) for a,i in x.events)
    marker = Decoding(0,float(gammaincc(x.n,total)),1,x.n,x.n)
    out = {m:{0:marker} for m in ("H","skip","S46-D")}
    for b,field in profile.encoders.items():
        def vector(events):
            return scores(*field.tables(events),b)
        original = vector(full)
        sv = original if k==len(full) else vector(positive)
        diff = sv-vector(negative) if j else sv
        for mode, value in (("H",original),("skip",sv)):
            n = len(full) if mode=="H" else k
            out[mode][b] = decide(value,units=n,types=n,count_words=x.wc,score_law=law.pos)
        best = int(diff.argmax())
        high = int(diff[best])
        p = min(1., len(diff)*law.sf(k,j,high))
        out["S46-D"][b] = Decoding(best,p,int((diff==high).sum()),k+j,k+j)
    return out,dict(heads=len(full),match=len(full)-k,miss=j)


def evaluate(tok, table, output):
    path = HERE.parent/"payload_boundary/gpu_answers.json"
    cases = json.loads(path.read_bytes())["answers"]
    results = []
    profiles = {}
    law = Difference()
    for r in cases:
        b = r["bits"]
        if not b:
            continue
        key = r["key"]
        if key not in profiles:
            profiles[key] = BoundaryPayload(tok,secret(key),score_law=law.pos)
        p = profiles[key]
        for edit in ("text","natural"):
            options, size = candidates(p,table,r[edit],law)
            if options["H"] != p.candidates(r[edit]):
                raise ArithmeticError("S38-H parity failed")
            row = dict(source=r["source"],bits=b,edit=edit,**size)
            for mode,opt in options.items():
                target = opt[b]
                outcomes = []
                for alpha in ALPHAS:
                    z = select(opt,alpha=alpha)
                    outcomes.append("abstain" if not z.detected else
                                    "correct" if (b,r["payload"])==(z.bits,z.value) else
                                    "marker" if not z.bits else "wrong_number")
                row[mode] = dict(raw=target.tied==1 and target.guess==r["payload"],
                                 tie=target.tied!=1,outcomes=outcomes)
            results.append(row)
    assert len(results)==48
    summary = {}
    for edit in ("text","natural"):
        summary[edit] = {}
        for b in (8,16):
            rows = [r for r in results if r["bits"]==b and r["edit"]==edit]
            assert len(rows)==12
            out = {k:sum(r[k] for r in rows) for k in ("heads","match","miss")}
            for mode in ("H","skip","S46-D"):
                counts = {k:sum(r[mode][k] for r in rows) for k in ("raw","tie")}
                for name in ("correct","abstain","marker","wrong_number"):
                    counts[name] = [sum(r[mode]["outcomes"][i]==name for r in rows)
                                    for i in range(len(ALPHAS))]
                out[mode] = counts
            summary[edit][b] = out
            print(edit,b,out)
    output.write_text(json.dumps(dict(source=hashlib.sha256(path.read_bytes()).hexdigest(),
                                      summary=summary,rows=results),indent=1)+"\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer",type=Path)
    parser.add_argument("table",type=Path)
    parser.add_argument("--output",type=Path,default=HERE/"payload.json")
    args = parser.parse_args()
    evaluate(tokenizer(args.tokenizer),prior(args.table),args.output)


if __name__ == "__main__":
    main()
