"""Form a finite lattice using only the ratings and public admissibility rules."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from time import process_time

import numpy as np

from ..semantic_s47.circle import length
from .geometry import cuts
from .live_blind import HERE, WIDTHS, check, data, dump

END = re.compile(r'[.!?][»”"]?(?=\s+|$)')


def segments(text):
    """Scan public sentence boundaries once. Do not lose an unpunctuated tail."""
    start = 0
    out = []
    for m in END.finditer(text):
        t = text[start:m.end()].strip()
        if t:
            out.append(t)
        start = m.end()
    if tail := text[start:].strip():
        out.append(tail)
    return out


def allowed(phrase):
    return (len(segments(phrase)) == 1 and any(m.end() == len(phrase) for m in END.finditer(phrase))
            and 0 < length(phrase, True) <= 45)


def lattice(doc, d, grades):
    m = len(d['facts'])
    n = max(6, (m+1)//2)
    if not 6 <= m <= 18:
        raise ValueError(m)
    proposed, approved, legal = [], [], {}
    for w, key in enumerate(WIDTHS, 1):
        for start, phrase in enumerate(d[key]):
            if phrase:
                proposed.append((start, w))
                if grades[doc, start, w] == '1111':
                    approved.append((start, w))
                    if allowed(phrase):
                        legal[start, w] = phrase
    all_paths = cuts(m, n)
    counts = dict(m=m, n=n, proposals=len(proposed), approved=len(approved), legal=len(legal),
                  all_paths=len(all_paths), proposed_paths=0, permitted_paths=0)
    chains, words = [], []
    for path in all_paths:
        edges = [(int(a), int(b)-int(a)) for a, b in zip(path, path[1:])]
        if all(edge in proposed for edge in edges):
            counts['proposed_paths'] += 1
        if all(edge in legal for edge in edges):
            counts['permitted_paths'] += 1
            phrases = tuple(legal[edge] for edge in edges)
            if segments(" ".join(phrases)) != list(phrases):
                raise ValueError("The public segmentation must recover the English path")
            chains.append(phrases)
            words.append(tuple(edge[1] for edge in edges))
    counts['distinct_texts'] = len(set(chains))
    counts['used_phrases'] = len({p for chain in chains for p in chain})
    return counts, chains, np.array(words, dtype=int).reshape(-1, n)


def sources(filename=HERE / 'live_reviews.json'):
    votes, grades = check(json.loads(filename.read_text()))
    for doc, d in data().items():
        info, chains, widths = lattice(doc, d, grades)
        yield doc, dict(info, votes=votes[doc]), chains, widths


def translate(model, inputs):
    # Reuse the exact supervised batch pipeline and all EOS checks from S47-B2.
    from ..semantic_s47.edit_translate import transfer
    result = transfer([dict(a=x, b=x) for x in inputs], model)
    del result['pairs']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--out', type=Path, default=HERE/'live_mt.json')
    args = parser.parse_args()
    inputs = {}
    for doc, info, chains, _ in sources():
        print(doc, info, flush=True)
        for phrases in chains:
            inputs.update(dict.fromkeys(phrases))
    if args.model and inputs:
        t = process_time()
        result = translate(args.model, inputs)
        if set(result['translations']) != set(inputs):
            raise ValueError('Missing translation')
        dump(args.out, result)
        print(len(inputs), 'translations. CPU', round(process_time()-t, 3), flush=True)


if __name__ == '__main__':
    main()
