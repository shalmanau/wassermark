"""One-byte capacity with exactly the S89-E choices, separate from the primary pilot."""
import argparse
from collections import Counter
from functools import lru_cache, reduce
import hashlib
import json
from operator import xor
from pathlib import Path
import time

from research.meaning_prior.prepare import N, load_corpus
from wassermark.abstract_code import split
from .byte_codec import ByteReader, signature, solve_byte
from .codec import SEEDS, choices, distance, words
from .editor import EDITS, unpack
from .editor_prepare import FROZEN
from .null import reference, sample
from .prepare import tidy
from .run import CHANNELS, load_maps, selected, versions


def false_alarms(snapshot, docs):
    samples, summary = sample(snapshot, docs)
    rows = []
    for lang, group in samples.items():
        for seed in SEEDS:
            reader = ByteReader(seed)
            for s in ('', ' ', '...', 'нуль '*20, group[0][1]+' '+group[0][1]):
                assert reader(s) is None
            count = sum(reader(text) is not None for _,text,_ in group)
            rows.append(dict(lang=lang, seed=seed, n=len(group), count=count,
                             cp95=reference(len(group), count)))
    return dict(rows=rows, excluded=summary)


def evaluate(d, proposals, table):
    source = list(map(tidy, d['sentences']))
    rows = [[source[i]] + group for i,group in enumerate(proposals)]
    tail = source[N:]
    channels = {s:versions(s, 'ru', table) for s in set(tail + [s for row in rows for s in row])}
    results = []
    for seed in SEEDS:
        reader = ByteReader(seed)
        labels = {s:{c:signature(words(out), seed) for c,out in record.items()
                       if c in ('clean','mt')} for s,record in channels.items()}
        base = {c:reduce(xor, (labels[s][c] for s in source), 0) for c in ('clean','mt')}
        changes = [[({c:labels[s][c]^labels[group[0]][c] for c in base},
                     distance(words(group[0]), words(s))) for s in group] for group in rows]

        @lru_cache(maxsize=None)
        def output(mask, reader=reader):
            chosen = selected(rows, tail, mask)
            text = ' '.join(chosen)
            pieces = split(text)
            if chosen != pieces:
                raise ValueError('Different sentence segmentation in S89-B')
            return {ch:reader(' '.join(channels[s][ch] for s in pieces)) for ch in CHANNELS}

        for method, views in [('source', ('clean',)), ('pair', ('clean','mt'))]:
            masks, counts = solve_byte(base, changes, seed, views)
            stats = Counter()
            trace = {ch:[] for ch in CHANNELS}
            for value, mask in enumerate(masks):
                if mask < 0:
                    stats['sender_refusal'] += 1
                    for data in trace.values():
                        data.append('--')
                    continue
                stats['sent'] += 1
                stats['edits'] += sum(bool(x) for x in choices(mask))
                stats['distance'] += sum(changes[i][j][1] for i,j in enumerate(choices(mask)))
                actual = output(mask)
                for ch, answer in actual.items():
                    trace[ch].append('..' if answer is None else f'{answer:02x}')
                    if ch in views:
                        assert answer == value
                    stats[ch] += int(answer == value)
                    stats[ch+'_refusal'] += int(answer is None)
                    stats[ch+'_wrong'] += int(answer is not None and answer != value)
            results.append(dict(seed=seed, method=method, masks=masks, counts=counts, stats=stats,
                                trace={ch:''.join(data) for ch,data in trace.items()}))
    return dict(id=d['id'], sizes=list(map(len,rows)), records=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'joint', 'editor', 'snapshot', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    start, cpu = time.perf_counter(), time.process_time()
    if hashlib.sha256(EDITS.read_bytes()).hexdigest() != FROZEN:
        raise ValueError('Different S89-E article deltas')
    docs = load_corpus(args.corpus)
    proposals = unpack(docs)
    table, metadata = load_maps(args.joint, args.editor)
    records = []
    for doc in docs:
        if doc['id'] not in proposals:
            continue
        result = evaluate(doc, proposals[doc['id']], table['ru'])
        records.append(result)
        print(doc['id'], [(r['stats'].get('sent',0), sum(r['counts'] or [])) for r in result['records']],
              round(time.process_time()-cpu, 2), flush=True)
    report = dict(articles=records, cache={n:v['sha256'] for n,v in metadata.items()},
                  null=false_alarms(args.snapshot, docs), seconds=time.perf_counter()-start,
                  cpu_seconds=time.process_time()-cpu)
    args.output.write_text(json.dumps(report, separators=(',',':'))+'\n')


if __name__ == '__main__':
    main()
