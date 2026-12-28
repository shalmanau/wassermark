"""Preregistered independent transfer to two externally authored explanations."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from research.sentence_payload.cli import _parts
from research.rewriting.editorial import render
from wassermark.sentence_payload import AlignedSentencePayload, SentencePayload, segments
from wassermark.word_payload import Pair
from wassermark.wordcode import words
from .pilot import CASES, SEEDS, alterations, code, cpu, key, summary
from .reader import Sync, perturbations

HASHES = {
    "birds": ("a0de29e936dd2a03e3c8d045f543530eb4cf819ce4bcd9ad91500d0c5117d056",
              "b18884eb31e2df16a2b037d63f6a127216a6857ab4a705855bf741ad7eb33ec7"),
    "noise": ("5ca7584cf4aacc400718e5a140cab38c0e8ce125d6b6c50fbcbceed330ce3bc4",
              "d79ad4916726d1ad423fb4da9088b60ad71f3683ead764aaa588771aa3cc4e5b"),
}


def source(name):
    folder = Path(__file__).parents[1]/"transfer"
    original, rewritten = (folder/(name+suffix) for suffix in (".json","_rewrite.json"))
    if tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in (original, rewritten)) != HASHES[name]:
        raise ValueError(f"{name} changed after protocols")
    choices = [[p if isinstance(p, Pair) else Pair(p,p) for p in s] for s in _parts(original)]
    alt = json.loads(rewritten.read_bytes())
    if not len(choices) == len(alt) == len(segments(" ".join(alt))):
        raise ValueError("inconsistent alignment")
    return choices, alt


def codec(family, k):
    if family == "base":
        return SentencePayload(k)
    if family == "aligned":
        return AlignedSentencePayload(k)
    return Sync(k, family="wider" if family == "wider" else "grouped",
                protection="two" if family == "two" else "one")


def prep(r, src):
    if isinstance(r, Sync):
        return r.base.prepare(src), r.admissible(len(src))
    return r.prepare(src), not isinstance(r, AlignedSentencePayload) or r.supports(len(src))


def coverage(src, family):
    rng = np.random.default_rng(85401)
    ranks = Counter()
    active, fractions = 0, []
    for _ in range(256):
        r = codec(family,rng.bytes(39)[:38])
        p, available = prep(r,src)
        active += int(available)
        rank = p.rank(16)
        fractions.append(2.**(rank-p.reader.long) if available else 0.)
        ranks[rank] += 1
    return dict(seed=85401, admissible=active, by_rank=ranks,
                width=p.reader.long, shifted_coverage=mean(fractions))


def events(before, alt, insert):
    yield from alterations(before, alt, insert)
    for i, x in enumerate(before):
        terms = words(x)
        if len(terms) >= 2:
            k = len(terms)//2
            yield "split", before[:i]+[" ".join(terms[:k])+".", " ".join(terms[k:])+"."]+before[i+1:]


def evaluate(name, src, alt, family):
    insert = "This point often raises questions." if name == "noise" else "Об этом часто спрашивают дети."
    report = []
    time_write, time_read = [], []
    checks = {"all": {}, "bits16": {}}
    for seed in SEEDS:
        r = codec(family, key(seed))
        p, available = prep(r,src)
        for bits, value in CASES:
            row = dict(seed=seed, bits=bits, value=value,
                       admissible=available, width=p.reader.long if bits == 16 else p.reader.short,
                       rank=p.rank(bits))
            report.append(row)
            start = cpu()
            if family == "certified":
                cert = r.certify(src,value,bits=bits)
                out = cert.written
                row.update(tries=cert.attempts, reason=cert.reason)
            else:
                out = r.encode(src,value,bits=bits)
                row["reason"] = "written" if out is not None else (
                    "unreachable" if available else "rank_or_length")
            time_write.append(cpu()-start)
            row["written"] = out is not None
            if out is None:
                continue
            before = render(src,out)
            row.update(changed=len(out.changed), words=len(words(out.text)), cost=out.cost,
                       sha256=hashlib.sha256(out.text.encode()).hexdigest(),
                       equal_phrases=sum(x == y for x,y in zip(before,alt,strict=True)))
            if family == "certified":
                seen = 0
                for seq in perturbations(r.base.symbols(out.text)):
                    assert code(r.read(seq),bits,value) == "right"
                    seen += 1
                assert seen == 64*len(src)+33
                row["rechecked"] = seen
            for event, after in events(before,alt,insert):
                text = " ".join(after)
                assert len(segments(text)) == len(after)
                start = cpu()
                h = r.decode(text)
                delay = cpu()-start
                if event in ("added", "lost", "replace"):
                    time_read.append(delay)
                result = code(h,bits,value)
                checks["all"].setdefault(event,Counter())[result] += 1
                if bits == 16:
                    checks["bits16"].setdefault(event,Counter())[result] += 1
                if family in ("grouped","wider","certified","two") and (
                        event in ("clean","replace","lost","added") or
                        (family == "two" and event in ("merge","split"))):
                    assert result == "right" or (result == "ambiguous" and family != "certified")
    written = [x for x in report if x["written"]]
    result = dict(attempts=report, writes=len(written), writes16=sum(x["bits"]==16 for x in written),
                  checks=checks, cpu_write=summary(time_write),
                  cpu_read=summary(time_read) if time_read else {},
                  cost=mean(x["cost"] for x in written) if written else None)
    if family == "certified":
        result["limits"] = {k:sum(x["tries"] <= k for x in written) for k in (1,4,16,32)}
        result["gate"] = result["writes"] >= 24 and result["writes16"] >= 11
    return result


def run(out):
    data = {}
    for name in HASHES:
        src, alt = source(name)
        entry = data[name] = dict(sha256=HASHES[name], sentences=len(src),
                                  options=sum(p.first != p.other for s in src for p in s),
                                  profiles={})
        for family in ("base","aligned","grouped","certified","wider","two"):
            v = entry["profiles"][family] = evaluate(name,src,alt,family)
            if family != "certified":
                v["coverage"] = coverage(src,family)
            print(name,family,v["writes"],v["writes16"],
                  v["checks"]["all"].get("lost"),v["checks"]["all"].get("added"),
                  v.get("limits",""),v.get("coverage",{}).get("shifted_coverage"),flush=True)
    out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
