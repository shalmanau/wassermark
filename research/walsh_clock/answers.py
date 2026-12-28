"""Blind reading of the full six-question R2S pilot. Output contains aggregates only."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np
from tokenizers import Tokenizer

from research.paired_prose.evaluate import quality, variants
from research.walsh_clock.r2s import ARMS, FROZEN, KEYS, LIMIT, MODELS, SYSTEM, base, parameters, secret
from wassermark.walsh_local import PayloadReader, automatic
from wassermark.wordcode import words, MIN_WORDS

ALPHAS = (.01, .001)
VIEWS = ('clean', 'typed', 'sub', 'forced', 'ins', 'del')
READERS = ('auto', 'width', 'declared')
TOKENIZER = 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'


def check(ok, error):
    if not ok:
        raise ValueError(error)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(file):
    return [json.loads(s) for s in file.read_text().splitlines()]


@dataclass(frozen=True)
class Decision:
    tag: tuple
    p: float
    tied: bool


def candidate(attempts, kind, bits, setting):
    if setting == 'declared':
        one = attempts[kind, bits]
        return Decision((kind, bits, one.guess), one.p, one.tied > 1)
    result = automatic(attempts, kind if setting == 'width' else None)
    a = (result.kind, result.bits)
    return Decision(a+(result.guess,), result.p, attempts[a].tied > 1)


def tally(items, setting):
    """Capture strict and payload-only recovery, with explicit refusal denominators."""
    answers = [r[setting] for r in items]
    exact = [a.tag == r['target'] for a, r in zip(answers, items)]
    user = [a.tag[1:] == r['target'][1:] for a, r in zip(answers, items)]
    result = dict(n=len(items), exact=sum(exact), value_exact=sum(user), ties=sum(a.tied for a in answers))
    if setting == 'declared':
        result['bits'] = sum(r['target'][1] for r in items)
        result['correct_bits'] = result['bits']-sum((a.tag[2]^r['target'][2]).bit_count()
                                                    for a, r in zip(answers, items))
    for alpha in ALPHAS:
        accepted = [a.p <= alpha for a in answers]
        before = [r['original'][setting].p <= alpha and r['original'][setting].tag == r['target']
                  for r in items]
        correct = [a and b for a, b in zip(accepted, exact)]
        result[str(alpha)] = dict(accepted=sum(accepted), exact=sum(correct),
            wrong=sum(accepted)-sum(correct), refused=len(items)-sum(accepted),
            value_exact=sum(a and b for a, b in zip(accepted, user)),
            started=sum(before), retained=sum(a and b for a, b in zip(before, correct)))
    return result


def view_group(name):
    return name if name in VIEWS else name.rsplit('_', 1)[0]


def plain_summary(observations):
    out = {}
    for pair in (None, 'clock', 'local', ('clock', 8), ('clock', 16), ('local', 8), ('local', 16)):
        key = 'auto' if pair is None else pair if isinstance(pair, str) else pair[0]+str(pair[1])
        out[key] = {}
        for action in VIEWS:
            scores = [x[pair].p if isinstance(pair, tuple) else automatic(x, pair).p
                      for r in observations for name, x in r['candidates'].items() if view_group(name) == action]
            out[key][action] = dict(n=len(scores), false_positive={str(a):sum(p <= a for p in scores)
                                                               for a in ALPHAS})
    return out


def marked_summary(observations):
    out = {k:[] for k in VIEWS}
    for r in observations:
        target = r['target']
        def decisions(f):
            return {k:candidate(f, *target[:2], k) for k in READERS}
        initial = decisions(r['candidates']['clean'])
        for name, data in r['candidates'].items():
            out[view_group(name)].append(dict(target=target, original=initial, **decisions(data)))
    return {read:{action:tally(items, read) for action, items in out.items()} for read in READERS}


def quality_report(observations):
    def total(name):
        return sum(r['record'][name] for r in observations if r['record'][name] is not None)
    times = [r['read_ms'] for r in observations]
    agg = {k:sum(r['quality'][k] for r in observations)
           for k in ('nonempty', 'words', 'complete', 'answer', 'copied', 'repeated')}
    agg.update({k:total(k) for k in ('tokens', 'seconds', 'sampler', 'forwards', 'decisions',
                                     'capped', 'incomplete_utf8', 'unavailable', 'raced', 'aligned')})
    agg.update(n=len(observations), short=sum(r['quality']['words'] < MIN_WORDS for r in observations),
               off_prefix=None if observations[0]['target'] is None else total('off_prefix'),
               units=sum(r['units'] for r in observations),
               entropy=sum(r['record']['entropy']*r['record']['decisions'] for r in observations)
                       / max(agg['decisions'], 1),
               mean_tri_shared=statistics.mean(r['quality']['common'] for r in observations),
               median_reader_ms=statistics.median(times),
               read_ms_range=[min(times), max(times)],
               ms_per_token=agg['seconds']*1000/max(agg['tokens'], 1))
    return agg


def gates(all_results, arm):
    baseline, report = all_results['plain']['quality'], all_results[arm]
    q, d = report['quality'], report['metrics']
    original = d['auto']['clean']['0.01']
    edited = d['auto']['forced']['0.01']
    checks = dict(before_threshold=d['declared']['clean']['exact'] >= 4,
                  clean=original['exact'] >= 3, forced=edited['exact'] >= 12,
                  no_clean_error=original['wrong'] == 0, few_edit_errors=edited['wrong'] <= 1,
                  complete=q['complete'] >= max(4, baseline['complete']-1),
                  answer=q['answer'] >= baseline['answer']-1)
    return dict(passed=all(checks.values()), conditions=checks)


def inspect_record(tok, row, question, i, arm, family):
    kind, bits, value = parameters(arm, i)
    n = len(row['ids'])
    raw = tok.decode(row['ids']).strip()
    txt = raw.rstrip('\ufffd')
    initial = base.prompt(tok, question, SYSTEM)
    check(row['source'] == question['source'] and row['arm'] == arm and row['model'] == family
          and row['key'] == KEYS[i%3] and row['seed'] == 97700+i
          and (row['kind'], row['bits'], row['payload']) == (kind, bits, value)
          and row['tokens'] == n <= LIMIT and row['capped'] == (n == LIMIT) and txt == row['text']
          and row['incomplete_utf8'] == (raw != txt) and '\ufffd' not in txt
          and 0 <= row['aligned'] <= row['raced'] <= row['decisions'] <= LIMIT
          and n <= row['decisions'] and row['prompt_tokens'] == len(initial)
          and row['block_width'] == (len(initial)+LIMIT+31)//32*32, 'R2S trace mismatch')
    reader = PayloadReader(tok, secret(row['key']))
    edits = base.reader(tok, 'absolute', row['key'])
    q = quality(txt, question)
    q['complete'] = q['complete'] and not row['incomplete_utf8']
    found = {}
    elapsed = None
    for name, text in variants(txt, edits):
        start = time.process_time_ns()
        found[name] = reader.candidates(text)
        if name == 'clean':
            elapsed = (time.process_time_ns()-start)/1.e6
        if name.startswith('forced_') and q['words']:
            check(len(edits.ids(text)) != len(edits.ids(txt)), 'Missing length change')
    check(len(found) == 22 and found['clean'] == found['typed'], 'Retyping or edit suite mismatch')
    target = (kind, bits, value) if bits else None
    units = found['clean'][kind, bits].units if bits else len(edits.ids(txt))
    check(row['aligned'] <= units, 'Too many shared events')
    return dict(record=row, candidates=found, target=target, units=units, quality=q, read_ms=elapsed)


def run(tokenizer, data, folder, out, r2l=None):
    check(digest(tokenizer) == TOKENIZER and digest(data) == FROZEN, 'Data changed')
    tok = Tokenizer.from_file(str(tokenizer))
    meta = json.loads((folder/'run.json').read_text())
    check(meta['data'] == FROZEN and meta['keys'] == list(KEYS) and meta['arms'] == list(ARMS)
          and meta['system'] == SYSTEM and (meta['limit'], meta['temp'], meta['top'],
          meta['threshold'], meta['subblock']) == (LIMIT, .85, 64, .90, 8), 'Wrong profile')
    questions = lines(data)
    expected = [(i, arm) for i in range(len(questions))
                for arm in np.random.default_rng([55101, i]).permutation(ARMS).tolist()]
    final = dict(metadata=meta, sha256=dict(tokenizer=TOKENIZER, questions=FROZEN), results={})
    for family, model in MODELS.items():
        check(meta['models'][family]['name'] == model and meta['models'][family]['n'] == len(expected),
              'Missing answers')
        records = lines(folder/(family+'.jsonl'))
        final['sha256'][family] = digest(folder/(family+'.jsonl'))
        by = {a:[] for a in ARMS}
        for (i, arm), record in zip(expected, records, strict=True):
            by[arm].append(inspect_record(tok, record, questions[i], i, arm, family))
        report = {}
        for arm, found in by.items():
            report[arm] = dict(quality=quality_report(found),
                metrics=plain_summary(found) if arm == 'plain' else marked_summary(found))
        if r2l is not None:
            rows = [r for r in lines(r2l/(family+'.jsonl')) if r['instruction']=='long' and r['arm']=='plain']
            check(len(rows) == len(questions), 'Missing R2L controls')
            matched = sum(all(a['record'][k] == b[k] for k in ('source', 'seed', 'key', 'ids', 'text'))
                          for a, b in zip(by['plain'], rows))
            report['plain']['r2l_matches'] = matched
        for arm in ARMS[1:]:
            report[arm]['gate'] = gates(report, arm)
            m = report[arm]['metrics']
            print(family, arm, 'no_threshold', m['declared']['clean']['exact'],
                  'clean', m['auto']['clean']['0.01']['exact'],
                  'forced', m['auto']['forced']['0.01']['exact'],
                  'passed', report[arm]['gate']['passed'], flush=True)
        final['results'][family] = report
    out.write_text(json.dumps(final, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('tokenizer', 'data', 'folder', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--r2l', type=Path)
    run(**vars(parser.parse_args()))
