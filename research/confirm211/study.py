"""Fresh release trial. Raw article texts never leave the working machine."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from random import Random
from time import perf_counter

from research.holdout198.attacks import local, position
from research.holdout198.cache import documents, fetch
from research.holdout198.study import messages, digest, EVAL_HASH
from wassermark.meaning_burst import receive, prepared
from wassermark.meaning_channel import recover, Found
from wassermark.meaning_protocol import recover as legacy
from wassermark.meaning_ladder import read16
from wassermark.meaning_native import safe_bank, prepare, checked_write
from wassermark.meaning_reviewcost import ReviewCost
from wassermark.meaning_transport import write
from wassermark.meaning_unordered import send16
from wassermark.meaning_text import apply, _pieces, words
from hashlib import sha256


def status(v, m):
    if not isinstance(v, Found) or v.tentative:
        return "miss"
    return "ok" if v.message == m else "wrong"


def tests(z, did):
    p, j, group = position(z, did)
    a = p.starts[group[0]]
    b = p.ends[group[-1]]
    rng = Random(int(did) + 211000)
    vocab = [x for x in p.tokens if x.isalpha()]
    for k in (2, 3, 4):
        new = ". ".join(
            " ".join(rng.choices(vocab, k=rng.randint(3, 10))) for _ in range(k)
        )
        updated = z[:a] + new + z[b:]
        assert _pieces(updated).n == p.n + k - 1
        yield "burst" + str(k), updated
        if len(group) >= k:
            t = z
            for cut in reversed(range(1, k)):
                point = p.starts[group[len(group) * cut // k]]
                t = t[:point] + ". " + t[point:]
            assert _pieces(t).n == p.n + k - 1 and p.tokens == _pieces(t).tokens
            yield "split" + str(k), t


def mix(text, did):
    p = _pieces(text)
    starts = (
        [0]
        + [j for j in range(1, len(p.tokens)) if p.groups[j - 1] != p.groups[j]]
        + [len(p.tokens)]
    )
    groups = [text[p.starts[i] : p.ends[j - 1]] for i, j in zip(starts, starts[1:])]
    Random(210000 + int(did)).shuffle(groups)
    return ". ".join(groups[:-1]) + "."


def labels(n, kind):
    if kind == "main":
        yield from ["release", "old", "base"] if n == 1000 else ["release", "old"]
    elif kind == "mini":
        yield from ["bag", "word", "phrase"]
    elif kind == "size" and n == 1000:
        yield from ["len40", "len48", "len64"]


def run(root, output, part, start, stop, shard, workers):
    src = root / "test.jsonl"
    assert sha256(src.read_bytes()).hexdigest() == EVAL_HASH
    output.mkdir(exist_ok=True, parents=True)
    for i, did, n, t in documents(src, start, stop, [1000, 750, 500]):
        if i % workers != shard:
            continue
        names = list(labels(n, part))
        if not names:
            continue
        raw, t1 = fetch(root / "cache" / str(n) / (did + ".json"), t)
        s = perf_counter()
        all_edits = prepare(t, raw)
        bank = safe_bank(t, all_edits)
        pre = perf_counter() - s
        style = ReviewCost(t)
        loads = messages(i, did, [None] * 160)
        row = dict(
            index=i,
            id=did,
            n=n,
            words=len(words(t)),
            sha=digest(t),
            choices=len(bank),
            proposal=t1,
            prepare=pre,
            trials={},
        )
        for name in names:
            msg = loads.get(name, loads["raw0"])
            s = perf_counter()
            reader = receive
            if name == "bag":
                msg = msg[-4:]
                reader = read16
                q = send16(t, msg, bank)
            elif name == "old":
                reader = legacy
                q = checked_write(t, msg, all_edits)
            elif name == "base":
                reader = recover
                q = write(t, msg, bank)
            else:
                q = write(t, msg, bank, release=True)
            out = row["trials"][name] = dict(
                clean="refused", seconds=round(perf_counter() - s, 6)
            )
            if not q:
                continue
            assert apply(t, q.edits) == q.text
            s = perf_counter()
            v = reader(q.text)
            out.update(
                clean=status(v, msg), read_ms=round((perf_counter() - s) * 1000, 3)
            )
            if out["clean"] != "ok":
                continue
            out.update(
                mode=v.method,
                edits=len(q.edits),
                cost=style.price(q.edits),
                width=q.width,
                sha=digest(q.text),
            )
            if v.method == "P":
                out["bonus"] = prepared(q.text, msg)
            tocheck = local(q.text, did)
            ops = list(q.edits)
            del ops[Random(198781 + int(did)).randrange(len(ops))]
            tocheck["undo"] = apply(t, ops)
            if name == "bag":
                tocheck["mix"] = mix(q.text, did)
            if name == "release" and n == 1000:
                for k, changed in tests(q.text, did):
                    tocheck[k] = changed
                    out[k + "-base"] = status(recover(changed), msg)
                tocheck["typed"] = " ".join(
                    q.text.lower().replace("ё", "е").split()
                ).upper()
            for k, changed in tocheck.items():
                out[k] = status(reader(changed), msg)
                if name == "bag" and (k in ("group", "mix") or q.width == 40):
                    assert out[k] == "ok", (name, k, out)
            if name in ("release", "old", "base", "bag", "phrase", "len40"):
                base = output / (did + "-" + str(n) + "-" + name)
                base.with_suffix(".txt").write_text(q.text)
                base.with_suffix(".json").write_text(
                    json.dumps([asdict(e) for e in q.edits], ensure_ascii=False)
                )
        dest = output / f"{i}-{n}-{part}.metrics"
        dest.write_text(json.dumps(row) + "\n")
        print(i, n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("root", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("part", choices=["main", "mini", "size"])
    p.add_argument("--start", type=int, default=80)
    p.add_argument("--stop", type=int, default=160)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
