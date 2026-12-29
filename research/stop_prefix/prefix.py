"""Replay S45. Prefix selection belongs to the writer, never to the detector."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from research.stop_sentence.blind import END, SHORT, SOURCE, collect, trim
from research.word_boundary_en.blind import WEIGHTS
from wassermark.prose_generate import vocabulary, TOKENIZER_SHA
from wassermark.word_tracks import TrackReader
from wassermark.word_track_race import TrackRace

HERE = Path(__file__).parent
REFERENCE = HERE.parent / "stop_sentence" / "results.json"
ALPHA = .01


def boundaries(text):
    return [match.end() for match in END.finditer(text)
            if not SHORT.search(text[:match.start() + 1])]


def prefix_costs(tokenizer, ids, text, stops):
    """Minimum observed native ID length for each character prefix.

    Decode native token prefixes, retaining trailing whitespace. A token can
    contain both the end of one sentence and the start of the next. Exact
    prefix comparison also handles a Unicode character split across IDs.
    """
    assert tokenizer.decode(ids).strip().rstrip("\ufffd") == text
    lengths = sorted(set(stops))
    assert all(0 < k <= len(text) for k in lengths)
    counts = {}
    i = 0
    fragment = ""
    for k in lengths:
        while not fragment.startswith(text[:k]):
            if i == len(ids):
                raise ValueError("unmatched source prefix")
            i += 1
            fragment = tokenizer.decode(ids[:i]).lstrip()
        counts[k] = i
    return counts


def stop_case(text, capped, ids, native, evaluate):
    """Materialize candidate boundaries for replay, stop checking at first success."""
    base = trim(text, capped)
    assert text.startswith(base)
    all_ends = boundaries(text)
    eligible = all_ends[5:]
    # This first pass computes accounting only. No detector calls here.
    costs = prefix_costs(native, ids, text, [len(base), *eligible,
                         *(k+1 for k in eligible if k < len(text))])

    def cost(k):
        if k == len(text):
            return len(ids)
        assert text[k].isspace()
        return costs[k+1]

    trials = []
    chosen = None
    for end in eligible:
        result = evaluate(text[:end])
        trials.append(dict(end=end, certified=result.worst <= ALPHA, worst=result.worst))
        if result.worst <= ALPHA:
            chosen = end
            break
    prior = evaluate(base)
    end = chosen if chosen is not None else len(base)
    final = evaluate(text[:end])
    assert end <= len(base) and (chosen is None or final.worst <= ALPHA)
    assert final.clean <= final.worst
    paid = len(ids) if chosen is None else cost(end)
    ceiling = len(ids) - cost(eligible[0]) if eligible else 0
    assert 0 <= len(ids) - paid <= ceiling
    return dict(boundaries=len(all_ends), attempts=trials, found=chosen is not None,
                end=end, base_end=len(base), changed=end != len(base),
                tokens=len(ids), paid=paid, saved=len(ids)-paid, ceiling=ceiling,
                displayed_before=costs[len(base)], displayed_after=costs[end],
                before=dict(clean=prior.clean,worst=prior.worst),
                after=dict(clean=final.clean,worst=final.worst))


def summarize(rows):
    results = {k:sum(r[k] for r in rows) for k in
               ("changed","found","tokens","paid","saved","ceiling","displayed_before","displayed_after")}
    results.update(n=len(rows), checks=sum(len(r["attempts"]) for r in rows),
                   eligible=sum(r["boundaries"] >= 6 for r in rows),
                   saving_cases=sum(r["saved"]>0 for r in rows))
    for k in ("clean","worst"):
        a = [r["before"][k] <= ALPHA for r in rows]
        b = [r["after"][k] <= ALPHA for r in rows]
        results[k] = dict(before=sum(a), after=sum(b),
                          gains=sum(not i and j for i,j in zip(a,b)),
                          losses=sum(i and not j for i,j in zip(a,b)))
    results["gate"] = (10 * results["saved"] >= results["tokens"]
                       and not results["clean"]["losses"] and not results["worst"]["losses"])
    return results


def compute(models):
    reference = json.loads(REFERENCE.read_bytes())
    original_hash = sha256((SOURCE / "answers.json").read_bytes()).hexdigest()
    assert original_hash == reference["hashes"]["word_boundary_en/answers.json"]
    index = {(r["question"], r["model"]):r["after"] for r in reference["rows"]
             if r["arm"] == "tracks"}
    token = vocabulary(models / "Qwen3-0.6B/tokenizer.json")
    readers = {}
    entries = []
    hashes = dict(answers=original_hash, reader=TOKENIZER_SHA,
                  s43=sha256(REFERENCE.read_bytes()).hexdigest())
    corpus = collect()
    for model, weights in WEIGHTS.items():
        path = models / weights / "tokenizer.json"
        native = Tokenizer.from_file(str(path))
        hashes[model] = sha256(path.read_bytes()).hexdigest()
        for question in range(1, 13):
            r = corpus[question,model,"tracks"]
            key = r["key"]
            if key not in readers:
                race = TrackRace(token, np.random.default_rng([8, key]).bytes(32))
                readers[key] = TrackReader(race, mode="rim1", scale=3)
            assert len(r["ids"]) == r["tokens"]
            obs = stop_case(r["text"], r["capped"], r["ids"], native, readers[key].certify)
            assert all(index[question,model][k] == v for k,v in obs["before"].items())
            entries.append(dict(question=question, model=model, key=key, **obs))
    groups = {m:summarize([r for r in entries if r["model"] == m]) for m in WEIGHTS}
    return dict(alpha=ALPHA, hashes=hashes, groups=groups,
                gate=all(v["gate"] for v in groups.values()), rows=entries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("--out", type=Path, default=HERE / "results.json")
    a = p.parse_args()
    report = compute(a.models)
    data = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if a.out.exists() and a.out.read_text() != data:
        raise ValueError("Please use a new file to store different results")
    a.out.write_text(data)
    print(report["groups"], report["gate"])
