"""Measure reachable text-count upper bounds, preserving only aggregate numbers."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import time

import numpy as np

from research.prose_context.prepare import digest, fetch_xml, normal, read_news, write_json
import wassermark.lexical as vocab


HC3_URL = ("https://huggingface.co/datasets/d0rj/HC3-ru/resolve/"
           "e60f89da8343057368b4c0d202e998db3124234d/data/train-00000-of-00001-dc34b686876c13f5.parquet")
HC3_SHA = "7057d41513a6092b261e8cceee83091ebd05b98c91449d534dce9ac4fd6d0c1b"
BAD = re.compile(r"(?:^|\n)\s*(?:[-*#>•]|\d+[.)]\s)|https?://|www\.|\x60|\*\*|"
                 r"(?<!\S)(?:[•*#]|\d+[.)])\s+|[{}]|(?:^|\n)[^\n.!?]{1,60}:\s*\n", re.I)
WORDS = re.compile("[а-яё]+|[a-z]+", re.I)


def count(text):
    return len(WORDS.findall(text))


def acceptable(text):
    tokens = WORDS.findall(text)
    return (30 <= len(tokens) <= 200 and not BAD.search(text)
            and sum(bool(re.fullmatch(r"[а-яё]+", w, re.I)) for w in tokens) >= .8 * len(tokens))


def hc3(directory):
    import pyarrow.parquet as pq

    path = directory / "HC3-ru.parquet"
    if not path.exists():
        import requests

        r = requests.get(HC3_URL, timeout=(15, 120))
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != HC3_SHA:
            raise ValueError("Unexpected HC3 version")
        path.write_bytes(r.content)
    if digest(path) != HC3_SHA:
        raise ValueError("HC3 cache changed")
    table = pq.read_table(path, columns=["question", "chatgpt_answers", "human_answers"], use_threads=False)
    seen, pairs, indices = set(), [], []
    for i in np.random.default_rng(91200).permutation(table.num_rows):
        q, ca, ha = (col[int(i)].as_py() for col in table.columns)
        if not ca or not ha or not q:
            continue
        a, b = ca[0] or "", ha[0] or ""
        keys = {normal(t) for t in (q, a, b)}
        if len(keys) != 3 or (seen & keys) or not acceptable(a) or not acceptable(b):
            continue
        seen.update(keys)
        pairs.append((a, b))
        indices.append(int(i))
        if len(pairs) == 200:
            break
    return dict(zip(("chat", "human"), zip(*pairs, strict=True), strict=True)), indices


def project(row):
    return tuple(sorted(WORDS.findall(row.lower().replace("ё", "е"))))


def rewrite(text, slots):
    value = text
    for s in slots[::-1]:
        alternative = next(t for j, t in enumerate(s.choices) if j != s.current)
        value = value[:s.start] + alternative + value[s.end:]
    return value


def measures(text, slots):
    total = math.prod(len(s.choices) for s in slots)
    return [count(text), len(slots), math.log2(total), int(total >= 4093), min(1., total/4093),
            min(1., 8*total/4093), int(total >= 400), min(1., total/400)]


def summary(rows):
    if not len(rows):
        return {"n": 0}
    names = ("words", "slots", "bits_upper", "sufficient_count_4093", "number_bound",
             "mark_bound", "sufficient_count_400", "bit_bound")
    a = np.array(rows)
    out = dict(n=len(a), means=dict(zip(names, a.mean(axis=0).tolist(), strict=True)),
               median_slots=float(np.median(a[:, 1])), median_bits=float(np.median(a[:, 2])),
               max_bits=float(a[:, 2].max()), zero=int(np.sum(a[:, 1] == 0)),
               count_4093=int(a[:, 3].sum()), count_400=int(a[:, 6].sum()))
    return out


def evaluate(directory, sample):
    groups, indexes = hc3(directory)
    news = read_news(fetch_xml(directory))
    groups["news"] = [" ".join(a["src"]) for a in news]
    result = dict(lexicon_sha256=digest(Path(vocab.__file__)), indexes=indexes, data={})
    selections, original_news, total = [], [], []
    for kind, texts in groups.items():
        rows, fixed = [], []
        rules = Counter()
        start = time.process_time()
        every = [vocab.lexical_slots(text) for text in texts]
        elapsed = time.process_time() - start
        for num, (text, slots) in enumerate(zip(texts, every, strict=True)):
            end = 0
            for s in slots:
                assert end <= s.start < s.end <= len(text)
                end = s.end
                assert len(set(map(project, s.choices))) == len(s.choices)
                assert s.choices[s.current] == text[s.start:s.end]
                assert s.costs[s.current] == 0 and all(c >= 0 for c in s.costs)
                rules[s.family] += 1
                for j, other in enumerate(s.choices):
                    if j == s.current:
                        continue
                    entry = dict(kind=kind, num=num, family=s.family,
                                 before=text[max(0, s.start-90):s.start],
                                 orig=text[s.start:s.end], other=other,
                                 after=text[s.end:s.end+90])
                    (original_news if kind == "news" else selections).append(entry)
            rows.append(measures(text, slots))
            fixed.append(measures(text, [s for s in slots if not s.family.startswith(("form_", "adj_"))]))
            if kind != "news":
                total.append(dict(kind=kind, num=num, n=len(slots), edited=rewrite(text, slots)))
        strata = {f"{a}-{b}": summary([r for r in rows if a <= r[0] <= b])
                  for a, b in ((30, 79), (80, 139), (140, 200), (201, 100000))}
        result["data"][kind] = dict(full=summary(rows), fixed=summary(fixed), strata=strata,
                                    families=dict(rules.most_common()), cpu_ms=elapsed*1000/len(texts))
    order = np.random.default_rng(91201).permutation(len(selections))
    observations = [selections[i] for i in order[:80]] + original_news
    result["review"] = dict(eligible_hc3=len(selections), eligible_news=len(original_news),
                            samples=[(x["kind"], x["num"], x["family"]) for x in observations])
    if sample is not None:
        sample = sample.resolve()
        if Path(__file__).resolve().parents[2] in sample.parents:
            raise ValueError("Review samples stay outside the repository")
        sample.mkdir(parents=True, exist_ok=True)
        write_json(sample / "sample.json", observations)
        write_json(sample / "all_edits.json", sorted(total, key=lambda a: -a["n"])[:20])
        write_json(sample / "eligible.json", selections + original_news)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--private-review", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    out = evaluate(args.directory, args.private_review)
    write_json(args.output, out)
    for k, row in out["data"].items():
        print(k, row["full"], row["families"])
