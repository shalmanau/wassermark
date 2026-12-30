"""Off-corpus false declarations on unedited Wikinews documents."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from scipy.stats import binomtest

from research.abstract_s84.corpus import SHA
from research.meaning_prior.prepare import load_corpus
from .codec import CHECKS, SEEDS, Reader, admissible, offset, signature, words


def reference(n, count):
    if not n:
        return None
    ci = binomtest(count, n).proportion_ci(confidence_level=.95, method='exact')
    return [round(x, 6) for x in ci]


def sample(path, docs):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != SHA:
            raise ValueError('Different S75 Wikinews snapshot')

    def key(tokens):
        return hashlib.sha256(' '.join(tokens).encode()).digest()

    occupied = {d['url'] for d in docs}
    contents = {key(words(' '.join(d['sentences']))) for d in docs}
    accepted = {lang:[] for lang in ('ru', 'en')}
    summary = {lang:Counter() for lang in accepted}
    with path.open(encoding='utf-8') as f:
        for index, line in enumerate(f):
            d = json.loads(line)
            lang = d['lang']
            if lang not in accepted or len(accepted[lang]) == 1000:
                continue
            text = ' '.join(d['text'])
            tokens = words(text)
            ident = key(tokens)
            if d['url'] in occupied or ident in contents:
                summary[lang]['duplicate_or_in_corpus'] += 1
                continue
            if not admissible(tokens):
                summary[lang]['degenerate'] += 1
                continue
            occupied.add(d['url'])
            contents.add(ident)
            accepted[lang].append((index, text, tokens))
            if all(len(group) == 1000 for group in accepted.values()):
                break
    return accepted, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'snapshot', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    start, cpu = time.perf_counter(), time.process_time()
    docs = load_corpus(args.corpus)
    samples, summary = sample(args.snapshot, docs)
    rows = []
    for lang, items in samples.items():
        summary[lang].update(dict(selected=len(items), last_index=items[-1][0]))
        for seed in SEEDS:
            decoded = [signature(tokens, seed) ^ offset(seed) for _, _, tokens in items]
            for k in CHECKS:
                reader = Reader(seed, k)
                hits = Counter()
                for (_, text, _), value in zip(items, decoded, strict=True):
                    value &= (1 << (4+k))-1
                    extracted = reader(text)
                    assert extracted == (value if value < 16 else None)
                    if extracted is not None:
                        hits[extracted] += 1
                for text in ['', ' ', '...', 'нуль '*20, items[0][1]+' '+items[0][1]]:
                    assert reader(text) is None
                n, count = len(items), sum(hits.values())
                rows.append(dict(lang=lang, seed=seed, check=k, n=n, count=count,
                                 histogram=[hits[i] for i in range(16)], cp95=reference(n, count)))
                print(lang, seed, k, count, n, flush=True)
    report = dict(snapshot=SHA, samples=summary, rows=rows,
                  seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu)
    args.output.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
