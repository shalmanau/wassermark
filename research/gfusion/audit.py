"""Reconcile D4 events and estimate canonical address overlap without scoring a key."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
import re

from tokenizers import Tokenizer

SOURCES = json.loads(Path(__file__).with_name('sources.json').read_text())
QWEN = 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'


def checked(path, expected):
    value = path.read_bytes()
    if hashlib.sha256(value).hexdigest() != expected:
        raise ValueError(f'Bad checksum {path.name}')
    return Tokenizer.from_str(value.decode())


def canonical(tok, text):
    # Independent reference, checked against wordcode and LocalRace in tests.
    words = re.findall(r'[а-я]+|[a-z]+', text.lower().replace('ё', 'е'))
    return tok.encode(' '.join(words), add_special_tokens=False).ids


def row(prefix):
    if not prefix:
        return -1, 0
    return prefix[-1], prefix.count(prefix[-1])-1


def projection(ids, src, dst, ready):
    final = canonical(dst, src.decode(ids))
    expected = {(row(final[:i]), t) for i, t in enumerate(final)}
    observed, used = set(), set()
    for i in sorted(ready):
        left = src.decode(ids[:i], skip_special_tokens=False)
        text = src.decode(ids[:i+1], skip_special_tokens=False)
        if text.endswith('\ufffd'):
            continue
        base = canonical(dst, left)
        new = canonical(dst, text)
        addr = row(base)
        if len(new) > len(base) and new[:len(base)] == base and addr not in used:
            observed.add((addr, new[len(base)]))
            used.add(addr)
    return dict(observed=len(observed), total=len(final), matched=len(expected & observed))


def check(trace, record, src, qwen):
    ids, events = trace['ids'], trace['events']
    n = len(ids)
    if src.decode(ids) != trace['text'] or n != record['length'] or n > 96:
        raise ValueError('Visible ID mismatch')
    if any(trace[k] != record[k] for k in ('calls', 'commits', 'prefill', 'seconds', 'eos')):
        raise ValueError('Work accounting mismatch')
    order, ready, original = {}, set(), set()
    visible_counts = Counter()
    before = step = 0
    for step, (index, group) in enumerate(groupby(events, key=lambda e:e['step']), 1):
        block = list(group)
        if index != step:
            raise ValueError('Mismatched call index')
        first = next(j for j in range(len(order)+1) if j not in order)
        for e in block:
            j = e['position']
            if e['ready'] != (j == first) or j < 0 or e['token'] == 128170:
                raise ValueError('Ready status or token mismatch')
            if j < n:
                visible_counts[step] += 1
                before += int(e['ready'])
        now = set(order)
        for e in block:
            j = e['position']
            if j < n and all(i in now for i in range(j)):
                original.add(j)
            now.add(j)
        for e in sorted(block, key=lambda x:x['position']):
            j = e['position']
            if j in order:
                raise ValueError('Repeated assignment')
            if j < n and all(i in order for i in range(j)):
                ready.add(j)
            order[j] = e['token']
    if (ids != [order[i] for i in range(n)] or 2 in ids or
            trace['eos'] and order.get(n) != 2 or not trace['eos'] and n != 96
            or record['ready'] != before or record['computed'] != len(events)
            or record['calls'] != step
            or record['simultaneous'] != sum(k for k in visible_counts.values() if k > 1)):
        raise ValueError('Incomplete trace')
    return dict(index=record['index'], visible=n, before=before, inside_original=len(original),
                inside_sorted=len(ready), visible_steps=len(visible_counts),
                text_sha256=hashlib.sha256(trace['text'].encode()).hexdigest(),
                projection={k:projection(ids, src, tok, ready)
                            for k, tok in [('native', src), ('qwen', qwen)]})


def run(folder, tokenizer, qwen, out):
    src = checked(tokenizer, SOURCES['files']['tokenizer.json'])
    reader = checked(qwen, QWEN)
    meta = json.loads((folder/'run.json').read_text())
    if (meta['revision'] != SOURCES['revision'] or meta['block'] != 32 or meta['gamma'] != .70
            or meta['temperature'] != 0 or meta['limit'] != 96 or len(meta['rows']) != 3
            or [s['name'] for s in meta['shards']] != sorted(SOURCES['bytes'])
            or sum(s['tensors'] for s in meta['shards']) != 5113):
        raise ValueError('Incomplete D4 run')
    results = []
    for i, row in enumerate(meta['rows']):
        if i != row['index']:
            raise ValueError('Row index mismatch')
        results.append(check(json.loads((folder/f'{i}.json').read_text()), row, src, reader))
    summary = {}
    for kind in ('native', 'qwen'):
        totals = Counter()
        for idx in (0, 2):
            totals.update(results[idx]['projection'][kind])
        summary[kind] = dict(totals, indicator=totals['matched']/math.sqrt(totals['total']))
    ratio = summary['qwen']['indicator']/summary['native']['indicator']
    data = dict(metadata=meta, audit=results, russian=summary, relative=ratio,
                admissible=summary['native']['matched']*2 >= sum(results[j]['visible'] for j in (0, 2)),
                preferred='qwen' if ratio >= .85 else 'native')
    out.write_text(json.dumps(data, indent=2)+'\n')
    print(results, summary, ratio)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('folder', 'tokenizer', 'qwen', 'out'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
