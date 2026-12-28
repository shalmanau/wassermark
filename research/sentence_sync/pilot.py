"""S9b planned comparison on the same permitted lexical choices as S9."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
from statistics import median
import time

import numpy as np

from research.sentence_payload.pilot import CASES, FROZEN, LENGTHS, SEEDS, ranks, source
from research.rewriting.editorial import rewritten, render
from wassermark.sentence_payload import SentencePayload, WIDTHS, segments
from wassermark.wordcode import words
from .reader import Sync


def cpu():
    return time.process_time_ns() / 1e6


def key(seed):
    return np.random.default_rng([72819, seed]).bytes(39)[:38]


def summary(times):
    return dict(n=len(times), median_ms=median(times), p95_ms=float(np.percentile(times, 95)))


def coverage(src, family, mode, alpha):
    rng = np.random.default_rng(85401)
    available = []
    actual = []
    for _ in range(256):
        r = Sync(rng.bytes(39)[:38], protection=mode, family=family, alpha=alpha)
        available.append([r.admissible(n) for n in LENGTHS])
        actual.append(ranks(r.base, src))
    active, actual = np.asarray(available), np.asarray(actual)
    result = []
    for j, n in enumerate(LENGTHS):
        row = dict(n=n, admissible=int(active[:,j].sum()))
        for i, width in enumerate((r.base.short, r.base.long)):
            rk = actual[:,j,i]
            row[str((8,16)[i])] = dict(
                width=width, coverage=float(np.mean(active[:,j] * (2.**(rk-width)))),
                rank_counts=dict(sorted(Counter(rk.tolist()).items())),
                full=int(np.sum(active[:,j] & (rk == width)))
            )
        result.append(row)
    return result


def code(hit, bits, value):
    if not hit.detected:
        return hit.reason
    return "right" if (hit.value,hit.bits) == (value,bits) else "wrong"


def alterations(before, alt, insert):
    for j in range(len(before)):
        yield "replace", before[:j]+[alt[j]]+before[j+1:]
        yield "lost", before[:j]+before[j+1:]
        if j+1 < len(before):
            a = " ".join(words(before[j])) + " " + before[j+1]
            yield "merge", before[:j]+[a]+before[j+2:]
    for j in range(len(before)+1):
        yield "added", before[:j]+[insert]+before[j:]
    yield "clean", before
    yield "all", alt
    yield "stripped", [" ".join(words(" ".join(before)))]


def double(before, alt, insert):
    # These are observed symbols of precisely the alternatives above.
    for i, j in combinations(range(len(before)), 2):
        x = list(before)
        x[i], x[j] = alt[i], alt[j]
        yield "replace_two", x
    for i in range(len(before)):
        x = list(before)
        x[i] = alt[i]
        for j in range(len(before)):
            if j != i:
                yield "lost_replace", x[:j]+x[j+1:]
        for j in range(len(before)+1):
            yield "added_replace", x[:j]+[insert]+x[j:]


def evaluate(src, alt, family, mode, alpha):
    checks, time_read, time_write = {}, [], []
    attempts = []
    insert = "Об этом часто спрашивают дети."
    for seed in SEEDS:
        if family == "base":
            r = model = SentencePayload(key(seed), alpha=alpha, protection=mode)
        else:
            r = Sync(key(seed), alpha=alpha, family=family, protection=mode)
            model = r.base
        alt_seq, ins = model.symbols(" ".join(alt)), model.symbol(insert)
        assert tuple(model.symbol(x) for x in alt) == alt_seq
        for bits, value in CASES:
            start = cpu()
            out = r.encode(src, value, bits=bits)
            time_write.append(cpu()-start)
            rec = dict(seed=seed, bits=bits, value=value, written=out is not None)
            attempts.append(rec)
            if out is None:
                continue
            rec.update(cost=out.cost, words=len(words(out.text)), changed=len(out.changed))
            before = render(src, out)
            assert len(segments(out.text)) == len(before)
            for name, x in alterations(before, alt, insert):
                text = " ".join(x)
                start = cpu()
                h = r.decode(text)
                delay = cpu()-start
                if name in ("lost","added","replace"):
                    time_read.append(delay)
                result = code(h, bits, value)
                checks.setdefault(name,Counter())[result] += 1
                if family != "base" and name in ("clean","lost","added","replace"):
                    assert result in ("right","ambiguous"), (family, name, rec, h)
            if mode == "two":
                z = model.symbols(out.text)
                assert min(len(words(x)) for x in before) > 0
                for name, seq in double(z, alt_seq, ins):
                    h = (r.read_vector(r.observation(seq)) if family == "base"
                         else r.read(seq))
                    result = code(h, bits, value)
                    checks.setdefault(name,Counter())[result] += 1
                    if family != "base":
                        assert result in ("right","ambiguous"), (family, name, rec, h)
    return dict(attempts=attempts, written=sum(z["written"] for z in attempts),
                checks=checks, cpu_read=summary(time_read), cpu_write=summary(time_write),
                bound=r.false_alarm)


def certificates(src):
    rows = []
    times = []
    for seed in SEEDS:
        r = Sync(key(seed))
        for bits, value in CASES:
            ordinary = r.encode(src, value, bits=bits)
            start = cpu()
            cert = r.certify(src, value, bits=bits)
            delay = cpu()-start
            times.append(delay)
            record = dict(seed=seed, bits=bits, value=value, reason=cert.reason,
                          attempts=cert.attempts, candidates=cert.candidates,
                          observations=cert.observations,
                          base_cost=None if ordinary is None else ordinary.cost)
            if cert.written:
                text = cert.written.text
                record.update(cost=cert.written.cost, changed=len(cert.written.changed),
                              sha256=hashlib.sha256(text.encode()).hexdigest())
                assert code(r.decode(text), bits, value) == "right"
                # Independently re-run the public reader all the way to Read.
                from .reader import perturbations
                seen = 0
                for x in perturbations(r.base.symbols(text)):
                    assert code(r.read(x), bits, value) == "right"
                    seen += 1
                assert seen == 1377
                record["rechecked"] = seen
            rows.append(record)
            print("cert", seed, bits, value, cert.attempts, cert.reason, flush=True)
    by_limit = {}
    for limit in (1,4,16,32):
        winner = [x for x in rows if x["reason"] == "certified" and x["attempts"] <= limit]
        by_limit[limit] = dict(certified=len(winner), messages16=sum(x["bits"] == 16 for x in winner))
    return dict(results=rows, limits=by_limit, cpu=summary(times))


def run(out):
    src, alt = source(), rewritten()
    result = dict(sha256=FROZEN, check_seed=85401, keys=256, profiles={})
    assert len(alt) == len(src) == 21
    for mode, alpha in (("one",.001),("one",.01),("two",.001),("two",.01)):
        profile = result["profiles"][f"{mode}-{alpha}"] = {}
        for family in ("base","grouped","known","wider"):
            entry = profile[family] = evaluate(src,alt,family,mode,alpha)
            if family in ("grouped","wider"):
                entry["coverage"] = coverage(src,family,mode,alpha)
            print(mode, alpha, family, entry["written"],
                  [entry["checks"][k] for k in ("lost","added","replace")],
                  round(entry["cpu_read"]["median_ms"],3),
                  round(entry.get("coverage",[{"16":{"coverage":0}}])[-1]["16"]["coverage"],5),
                  flush=True)
        if mode == "one" and alpha == .001:
            result["certificate"] = certificates(src)
    primary = result["profiles"]["one-0.001"]["grouped"]
    control = result["profiles"]["one-0.001"]["base"]
    passed = (primary["written"] >= .9*27 and primary["coverage"][-1]["16"]["coverage"] >= .95
              and primary["cpu_read"]["median_ms"] < 10)
    for task in ("lost","added"):
        success = primary["checks"][task]["right"] / primary["checks"][task].total()
        base = control["checks"][task]["right"] / control["checks"][task].total()
        passed = passed and success >= .98 and success-base >= .3
    result.update(pass_primary=passed, pass_certificate=result["certificate"]["limits"][32]["certified"]>=.9*27)
    out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("gate", passed, result["pass_certificate"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
