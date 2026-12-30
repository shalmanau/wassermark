"""One fixed free retelling per available S89-E output. No language model needed."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from research.meaning_prior.prepare import load_corpus
from wassermark.abstract_code import split
from .codec import Reader, SEEDS, words
from .editor import unpack
from .rerun import delivered_text
from .run import HERE


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def measure(source, proposal, target):
    assert isinstance(proposal, str) and proposal.strip()
    assert all(c.isprintable() and unicodedata.category(c) != 'Cf' for c in proposal)
    a, b = words(source), words(proposal)
    count_a, count_b = Counter(a), Counter(b)
    source_quotes = re.findall('«[^»]+»', source)
    source_digits = Counter(re.findall(r'\d+', source))
    result_digits = Counter(re.findall(r'\d+', proposal))
    reader = Reader(SEEDS[0], 7)
    assert reader(source) == target
    assert reader(' '.join(reversed(a))) == target
    assert reader(' '.join(source.split()).upper()) == target
    assert reader(source + ' ' + source) is None
    return dict(words_before=len(a), words_after=len(b),
                sentences_before=len(split(source)), sentences_after=len(split(proposal)),
                intersection=sum((count_a & count_b).values()),
                odd_support_difference=sum(n % 2 for c in [count_a-count_b, count_b-count_a]
                                           for n in c.values()),
                quotes_before=len(source_quotes), retained_quotes=sum(q in proposal for q in source_quotes),
                different_digits=(source_digits != result_digits), hash=digest(proposal),
                read=reader(proposal), correct=reader(proposal) == target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus', type=Path)
    parser.add_argument('--retold', type=Path, default=HERE/'retold.json')
    parser.add_argument('--rerun', type=Path, default=HERE/'rerun.json')
    parser.add_argument('--report', type=Path, default=HERE/'editor_run.json')
    args = parser.parse_args()
    docs = load_corpus(args.corpus)
    edits = unpack(docs)
    docs = {d['id']:d for d in docs}
    rerun = json.loads(args.rerun.read_text())['articles']
    report = json.loads(args.report.read_text())['articles']
    retold = json.loads(args.retold.read_text())
    assert set(retold) == {key for key, rec in rerun.items() if not rec.get('missing')}
    output = {}
    for d in report:
        key = d['id']
        rec = rerun[key]
        if rec.get('missing'):
            continue
        row = next(r for r in d['pools']['full']['records'] if
                   r['seed'] == SEEDS[0] and r['check'] == 7 and r['method'] == 'pair')
        source = delivered_text(docs[key], edits[key], row['masks'][rec['value']])
        assert digest(source) == rec['input_sha256']
        output[key] = measure(source, retold[key], rec['value'])
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
