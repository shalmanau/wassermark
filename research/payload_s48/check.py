"""Finite witness check. The word inventory is drawn only from published S38-G answers."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from wassermark.prose_generate import vocabulary
from wassermark.wordcode import words
from .code import LAW, W, WIDTHS, Field, heads, index, project, read


def dictionary(tok, pool, space):
    d = {}
    for w in sorted(set(pool)):
        first = tok.encode((" " if space else "") + w, add_special_tokens=False).ids[0]
        d.setdefault(first, w)
    return d


def inventory(field, lex, i):
    row = {}
    for x, word in lex[bool(i)].items():
        row.setdefault(field.base(i, x), word)
        if len(row) == 32:
            break
    return row


def verify(tok, field, lex, stream, hit, alpha):
    if not hit.witness:
        return None
    i, y = hit.witness
    replacement = inventory(field, lex, i).get(y)
    if replacement is None:
        return False
    other = stream.copy()
    other[i] = replacement
    assert words(" ".join(other)) == other and stream[i] != replacement
    second = field.detect(tok, " ".join(other), alpha=alpha)
    if second.detected and (hit.bits, hit.value) == (second.bits, second.value):
        raise AssertionError("witness did not change read-out")
    return True


def witness(tok, lex):
    n = 70
    records = []
    counts = Counter()
    for seed in range(484801, 484813):
        field = Field(seed)
        choices = [inventory(field, lex, j) for j in range(200)]
        counts.update(map(len, choices))
        a = np.array([field.row(i) for i in range(n)])
        for b in WIDTHS:
            m = index(b, 0 if b else None)
            h = project(a, m)
            s = LAW.cutoff(n, b, .01)
            blocks, r = divmod(s, int(W.max()))
            weak = np.zeros(n, dtype=np.uint8)
            weak[:blocks] = 31
            if r:
                weak[blocks] = np.searchsorted(W, r)
            for desc, z in (("weak", weak), ("strong", np.full(n, 31, np.uint8))):
                row = dict(seed=seed, bits=b, test=desc, total=int(W[z].sum()), k=s)
                stream = [d.get(x) for d, x in zip(choices[:n], h ^ z, strict=True)]
                if None in stream:
                    row["status"] = "missing"
                else:
                    line = " ".join(stream)
                    base, rows = field.layout(tok, line)
                    assert np.array_equal(rows, a) and np.array_equal(h ^ base, z)
                    hit = read(base, rows)
                    have = verify(tok, field, lex, stream, hit, .01)
                    if hit.detected and index(hit.bits, hit.value) == m:
                        row["status"] = "certified" if hit.certified else (
                            "verified" if have else "no_word")
                    else:
                        row["status"] = "wrong" if hit.detected else "abstain"
                records.append(row)
    summary = {k:dict(Counter(r["status"] for r in records if r["test"]==k))
               for k in ("weak", "strong")}
    return dict(coverage=dict(counts), summary=summary, cases=records)


def wilson(k, n):
    z = 1.959963984540054
    d = 1+z*z/n
    mid = (k/n+z*z/(2*n))/d
    half = z*np.sqrt((k/n)*(1-k/n)/n+z*z/(4*n*n))/d
    return [max(0., float(mid-half)), min(1., float(mid+half))]


def fixed(tok, lex, sample):
    ids = heads(tok, " ".join(sample))
    res = {alpha:Counter() for alpha in (.01, .001)}
    for seed in range(489000, 493096):
        field = Field(seed)
        base = np.array([field.base(i, t) for i, t in enumerate(ids)], np.uint8)
        rows = np.array([field.row(i) for i in range(len(ids))])
        for alpha, tally in res.items():
            hit = read(base, rows, alpha)
            tally["draws"] += 1
            if hit.p <= alpha:
                tally["past_any"] += 1
            if hit.detected:
                tally["hits"] += 1
                tally[f"b{hit.bits}"] += 1
                tally["robust"] += int(hit.certified)
                verified = verify(tok, field, lex, sample, hit, alpha)
                tally["broken"] += int(verified is True)
                tally["missing"] += int(verified is False)
            if hit.reason == "tie":
                tally["tie"] += 1
    return {str(k):dict(row, wilson=wilson(row["hits"], row["draws"])) for k,row in res.items()}


def run(tok):
    path = Path(__file__).parents[1]/"payload_boundary"/"gpu_answers.json"
    pool = [w for row in json.loads(path.read_bytes())["answers"] for w in words(row["text"])]
    lex = [dictionary(tok, pool, flag) for flag in (False, True)]
    data = dict(hash=hashlib.sha256(path.read_bytes()).hexdigest(),
                words=len(set(pool)), heads=list(map(len, lex)), witness=witness(tok, lex),
                null=fixed(tok, lex, pool[:100]))
    return data


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("tok")
    arg.add_argument("out", type=Path)
    opt = arg.parse_args()
    result = run(vocabulary(opt.tok))
    opt.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result["words"], result["heads"], result["witness"]["coverage"],
          result["witness"]["summary"], result["null"])
