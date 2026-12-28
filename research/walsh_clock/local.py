"""S5-L small matched replay on the trajectories specified in LOCAL_PLAN.md."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer

from research.clock_race.frozen import versions
from research.walsh_clock.replay import SEED, VIEWS, decode_prefix, inputs, read, save, summary
from wassermark.qwen25 import MASK
from wassermark.walsh_local import LocalClasses, WalshLocal
from wassermark.wordcode import words


def trial(classes, group, data, bits, repeat):
    seeds = np.random.SeedSequence([SEED, group, bits, repeat]).spawn(4)
    field, payload, coins, edit = [np.random.default_rng(s) for s in seeds]
    key = field.bytes(32)
    message = int(payload.integers(1 << bits))
    sender = WalshLocal(classes, key, bits=bits, message=message)
    reader = WalshLocal(classes, key, bits=bits)
    sampler = sender.sampler(coins)
    pieces, history = [], []
    issued = []
    off_prefix = 0
    tic = time.process_time_ns()
    sep = classes.tok.encode(' ', add_special_tokens=False).ids
    for ids, prob, order in data:
        out = [MASK]*len(ids)
        doc_events = [None]*len(ids)
        for t in order:
            prefix = history + out[:t]
            off_prefix += int(MASK in prefix)
            n = len(sampler.counts)
            out[t] = sampler.draw(prob[t], ids[t], prefix)
            if len(sampler.counts) > n:
                doc_events[t] = next(reversed(sampler.counts))
        pieces.append(out)
        issued.extend(doc_events)
        history.extend(out + sep)
    draw_ms = (time.process_time_ns()-tic)/1.e6
    total = sum(map(len, pieces))
    if Counter(k for k in issued if k) != sampler.counts:
        raise AssertionError('Repeated assignment')
    result = {}
    for length in (64, 128, 256, 320, total):
        text, ids = decode_prefix(classes.tok, pieces, length)
        actual = Counter(k for k in issued[:len(ids)] if k)
        original, typed, _, deleted, forced, gone = versions(classes.tok, text, edit)
        found, extra, first = {}, {}, None
        for name, string in zip(VIEWS, (original, typed, forced, deleted, gone), strict=True):
            if name == 'typed':
                if classes.histogram(string) != first or len(words(string)) != extra['words']:
                    raise AssertionError('Retyping changed detector inputs')
                found[name] = found['clean']
                continue
            counts, nwords, _, _, _, decision, ms = read(reader, string)
            found[name] = decision
            if name == 'clean':
                first = counts
                extra = dict(tokens=length, words=nwords, units=decision.units,
                             issued=sum(actual.values()), matched=sum((actual & counts).values()),
                             read_ms=ms)
            if name == 'forced':
                extra['matched_after_edit'] = sum((first & counts).values())
        result[length] = dict(info=extra, detected=found)
    return dict(message=message, draw_ms=draw_ms, off_prefix=off_prefix, by_length=result)


def evaluate(classes, name, group, data, bits, earlier):
    trials = [trial(classes, group, data, bits, i) for i in range(16)]
    messages = [row['message'] for row in trials]
    report = dict(draws=len(trials), median_draw_ms=float(np.median([r['draw_ms'] for r in trials])),
                  off_prefix=trials[0]['off_prefix'], lengths={})
    for length in trials[0]['by_length']:
        rows = [r['by_length'][length] for r in trials]
        agg = {k:float(np.mean([r['info'][k] for r in rows])) for k in rows[0]['info']}
        agg['median_detect_ms'] = float(np.median([r['info']['read_ms'] for r in rows]))
        agg['p95_detect_ms'] = float(np.quantile([r['info']['read_ms'] for r in rows], .95))
        record = dict(means=agg, reader=summary(rows, messages, bits, 'detected'))
        prev = earlier['lengths'][str(length)]['reader']['forced']['0.01']['exact']
        record['gain'] = record['reader']['forced']['0.01']['exact']-prev
        report['lengths'][str(length)] = record
    m = report['lengths']['320']
    print(name, bits, m['reader']['clean']['exact'], m['reader']['forced']['0.01']['exact'],
          m['gain'], flush=True)
    return report


def run(args):
    groups, checksums = inputs(args.tokenizer, args.trace, args.extended)
    pilot = json.loads(Path(__file__).with_name('screen.json').read_text())
    if pilot['sha256'] != checksums or pilot['stage'] != 'screen':
        raise ValueError('Earlier pilot differs')
    classes = LocalClasses(Tokenizer.from_file(str(args.tokenizer)))
    result = dict(sha256=checksums, seed=SEED, n=16, by_bits={})
    for k in ('8', '16'):
        item = {}
        result['by_bits'][k] = item
        for i, (name, data) in enumerate(groups):
            prior = pilot['by_bits'][k]['groups'][name]['proposed']
            item[name] = evaluate(classes, name, i, data, int(k), prior)
            save(args.out, result)
    result['passed'] = any(row['lengths']['320']['gain'] >= 3
                           for group in result['by_bits'].values() for row in group.values())
    save(args.out, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('tokenizer', 'trace', 'extended', 'out'):
        parser.add_argument(key, type=Path)
    run(parser.parse_args())
