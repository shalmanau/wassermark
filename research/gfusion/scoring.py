"""Reconcile D4b, prepare a blind packet and, separately, score the predeclared channels."""
from __future__ import annotations

import argparse
import hashlib
from itertools import groupby
import json
from pathlib import Path
import statistics
import time

import numpy as np
from scipy.special import gammaincc

from research.edit_alignment.edits import changes
from research.gfusion.audit import SOURCES, checked
from wassermark.local_race import LocalRace
from wassermark.walsh_local import LocalClasses, WalshLocal
from wassermark.wordcode import lexical_text, words, MIN_WORDS

QUESTIONS = Path(__file__).with_name('questions.json')
SHA = 'f18cd0aed9299fab10e9b61ac6529b78f2b049ec4cd2ea8f06ebf55dc6b3f1f0'
ARMS = ('plain', 'local', 'local8')
KEYS = (3211, 3253, 3299)
VIEWS = ('clean', 'typed', 'sub', 'forced', 'ins', 'del')
LEVELS = (.01, .001)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def order():
    rng = np.random.default_rng(54123)
    return [rng.permutation(ARMS).tolist() for _ in range(6)]


def packet(records, questions):
    output = []
    for i, arms in enumerate(order()):
        row = dict(questions[i])
        row['candidates'] = [records[i, arm]['text'] for arm in arms]
        output.append(row)
    return output


def ratings(path):
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    require(len(rows) == 6 and all(len(r) == 3 and all(len(s)==4 and set(s)<=set('01') for s in r)
                                   for r in rows), 'Expected six lines of three four-bit ratings')
    return {(i, arm):value for i, (arms, values) in enumerate(zip(order(), rows, strict=True))
            for arm, value in zip(arms, values, strict=True)}


def verify_trace(r, tok):
    ids, events = r['ids'], r['events']
    n = len(ids)
    raw = tok.decode(ids)
    require(n == r['length'] <= 288 and all(2 < t < 128000 for t in ids)
            and raw.rstrip('\ufffd') == r['text'] and r['incomplete_utf8'] == (raw != r['text'])
            and '\ufffd' not in r['text'], 'Wrong visible text or encoding')
    seen = {}
    prompt = r['prompt_length']
    width = ((prompt+288+31)//32)*32
    require(r['prefill']==prompt//32, 'Wrong number of prefill blocks')
    actual = early = off = simultaneous = step = 0
    for step, (index, group) in enumerate(groupby(events, key=lambda e:e['step']), 1):
        block = list(group)
        positions = [e['position'] for e in block]
        require(index == step and positions == sorted(positions), 'Unsorted decisions')
        first = next(i for i in range(len(seen)+1) if i not in seen)
        visible = sum(j < n for j in positions)
        simultaneous += visible if visible > 1 else 0
        for e in block:
            j = e['position']
            require(0 <= j < width-prompt and (j+prompt)//32 == (first+prompt)//32
                    and j not in seen and 2 <= e['token'] < 128000
                    and e['ready'] == (j == first), 'Wrong exposure trace')
            known = all(k in seen for k in range(j))
            off += int(not known)
            if j < n:
                actual += int(known)
                early += int(e['ready'])
            seen[j] = e['token']
    require((n == 288 if not r['eos'] else n < 288 and seen.get(n) == 2) and len(events) == r['computed']
            and [seen[j] for j in range(n)] == ids and step == r['calls']
            and r['ready'] == actual and r['off_prefix'] == off
            and r['ready_before'] == early and r['simultaneous'] == simultaneous,
            'Visibility or EOS mismatch')
    canonical = tok.encode(lexical_text(r['text']), add_special_tokens=False).ids
    require(r['units'] == len(canonical) and 0 <= r['aligned'] <= min(r['units'], r['raced'])
            and r['raced'] <= len(events)-off, 'Invalid address counts')


def load(folder, token_file):
    tok = checked(token_file, SOURCES['files']['tokenizer.json'])
    meta = json.loads((folder/'run.json').read_text())
    require(meta['revision'] == SOURCES['revision'] and meta['vocab']=='GFusion'
            and meta['questions'] == SHA == digest(QUESTIONS) and meta['arms'] == list(ARMS)
            and (meta['gamma'], meta['block'], meta['temperature'], meta['top'], meta['limit'])
                == (.70, 32, .75, 64, 288)
            and meta['widths'] == [1376]*6 and len(meta['rows']) == 18
            and [s['name'] for s in meta['shards']] == sorted(SOURCES['bytes'])
            and sum(s['tensors'] for s in meta['shards']) == 5113, 'Incomplete D4b')
    questions = json.loads(QUESTIONS.read_text())['questions']
    records = {}
    expected = [(i, arm) for i in range(6)
                for arm in np.random.default_rng([54119, i]).permutation(ARMS).tolist()]
    for (i, arm), meta_row in zip(expected, meta['rows'], strict=True):
        row = json.loads((folder/f'{i}-{arm}.json').read_text())
        message = int(np.random.default_rng([54117, i]).integers(256)) if arm == 'local8' else None
        require(all(row[k] == v for k,v in meta_row.items()) and row['arm'] == arm and row['index'] == i
                and row['seed'] == 82300+i and row['key'] == KEYS[i%3] and row['payload'] == message
                and row['prompt_length'] == [1061, 1066, 1065, 1063, 1063, 1058][i],
                'Wrong question, arm, seed or payload')
        verify_trace(row, tok)
        records[i, arm] = row
    return meta, tok, questions, records


def variants(text, reader):
    units = words(text)
    if len(units) >= 3:
        for name, _, s in changes(text):
            yield name, s
    else:
        yield 'clean', text
        yield 'typed', lexical_text(text)
        for group in ('sub', 'ins', 'del'):
            for fraction in (10, 30, 50, 70, 90):
                yield f'{group}_{fraction}', text
    length = len(reader.ids(text))
    for f in (10, 30, 50, 70, 90):
        if not units:
            yield f'forced_{f}', text
            continue
        i = len(units)*f//100
        for token in ('например', 'электромагнитный', 'термодинамический', 'и', 'непоследовательность'):
            s = ' '.join(units[:i]+[token]+units[i+1:])
            if len(reader.ids(s)) != length:
                yield f'forced_{f}', s
                break
        else:
            raise ValueError('No valid BPE-changing substitution')


def read(row, tok):
    key = np.random.default_rng([8, row['key']]).bytes(32)
    presence = LocalRace(tok, key)
    number = WalshLocal(LocalClasses(tok), key, bits=8)
    metrics = {}
    for name, text in variants(row['text'], presence):
        start = time.process_time_ns()
        event = presence.detect(text)
        p = float(gammaincc(event['units'], event['s1'])) if event['count'] >= MIN_WORDS else 1.
        midway = time.process_time_ns()
        guess = number.detect(text)
        elapsed = time.process_time_ns()
        metrics[name] = dict(p=p, payload=guess.guess, data_p=guess.p, tie=guess.tied > 1)
        if name == 'clean':
            ms = dict(presence=(midway-start)/1.e6, payload=(elapsed-midway)/1.e6)
    require(len(metrics) == 22 and metrics['clean'] == metrics['typed'], 'Retyping mismatch')
    return dict(metrics=metrics, ms=ms, target=row['payload'])


def aggregate(trials, method, action):
    tests = []
    for case in trials:
        truth = case['target']
        for k, view in case['metrics'].items():
            if k.split('_')[0] == action:
                tests.append((case['metrics']['clean'], view, truth))
    require(len(tests) == len(trials)*(1 if action in ('clean', 'typed') else 5), 'Missing positions')
    out = dict(n=len(tests))
    has_message = method == 'local8' and tests[0][2] is not None
    if has_message:
        out.update(exact=sum(v['payload'] == t for _, v, t in tests),
                   correct_bits=sum(8-(v['payload']^t).bit_count() for _, v, t in tests),
                   ties=sum(v['tie'] for _, v, t in tests))
    p = 'data_p' if method == 'local8' else 'p'
    for alpha in LEVELS:
        hits = 0
        before = correct = retained = 0
        for initial, view, target in tests:
            start = initial[p] <= alpha and (not has_message or initial['payload'] == target)
            detected = view[p] <= alpha
            success = detected and (not has_message or view['payload'] == target)
            hits += int(detected)
            correct += int(success)
            before += int(start)
            retained += int(start and success)
        metrics = dict(accepted=hits, refused=len(tests)-hits, started=before, retained=retained)
        if has_message:
            metrics.update(exact=correct, wrong=hits-correct)
        out[str(alpha)] = metrics
    return out


def statistics_by_arm(records, scores, tok, arm):
    rows = [records[i, arm] for i in range(6)]
    quality = [scores[i, arm] for i in range(6)]
    n = [len(words(r['text'])) for r in rows]
    totals = {k:sum(r[k] for r in rows) for k in
              ('length', 'computed', 'calls', 'prefill', 'commits', 'eos', 'incomplete_utf8',
               'simultaneous', 'ready_before', 'ready', 'off_prefix', 'units', 'raced', 'aligned',
               'seconds', 'sampled_s')}
    totals['hidden_or_eos'] = totals['computed'] - totals['length']
    totals['all_calls'] = totals['calls'] + totals['commits'] + totals['prefill']
    totals['tokens_per_call_all'] = totals['length']/totals['all_calls']
    totals['entropy_per_decision'] = sum(r['entropy']*r['computed'] for r in rows)/totals['computed']
    totals['tokens_per_call'] = totals['length']/totals['calls']
    totals['ms_per_bpe'] = 1.e3*totals['seconds']/max(totals['length'], 1)
    totals['peak_bytes'] = [max(r['devices'][i]['peak_allocated'] for r in rows) for i in range(2)]
    trials = [read(r, tok) for r in rows]
    totals['median_ms'] = {k:statistics.median(c['ms'][k] for c in trials) for k in ('presence','payload')}
    judged = {name:sum(s[j]=='1' for s in quality)
              for j, name in enumerate(('natural', 'correct', 'complete', 'prose'))}
    judged.update(strict=quality.count('1111'), words=sum(n), in_range=sum(120<=m<=150 for m in n))
    tests = ('local', 'local8') if arm=='plain' else (arm,)
    stats = {m:{k:aggregate(trials, m, k) for k in VIEWS} for m in tests}
    if arm != 'plain':
        strict = [trial for trial, grade in zip(trials,quality,strict=True) if grade == '1111']
        judged['strict_and_readable'] = {}
        for level in LEVELS:
            def correct(item):
                event = item['metrics']['clean']
                if arm=='local':
                    return event['p'] <= level
                return event['data_p'] <= level and event['payload']==item['target']
            judged['strict_and_readable'][str(level)] = sum(map(correct,strict))
    return dict(metrics=stats, quality=judged, budget=totals)


def evaluate(meta, records, scores, tok):
    grouped = {arm:statistics_by_arm(records, scores, tok, arm) for arm in ARMS}
    baseline = grouped['plain']['quality']['strict']
    for arm, result in grouped.items():
        budget, quality = result['budget'], result['quality']
        criteria = dict(language=quality['strict'] >= max(4, baseline-1),
                        unready=budget['ready'] < budget['length'], grouped=budget['tokens_per_call'] >= 1.05)
        if arm == 'local':
            metrics = result['metrics'][arm]
            criteria.update(clean=metrics['clean']['0.01']['accepted'] >= 4,
                            forced=metrics['forced']['0.01']['accepted'] >= 18)
        if arm == 'local8':
            metrics = result['metrics'][arm]
            criteria.update(full=metrics['clean']['exact'] >= 4,
                            clean=metrics['clean']['0.01']['exact'] >= 3,
                            forced=metrics['forced']['0.01']['exact'] >= 12,
                            false_clean=metrics['clean']['0.01']['wrong'] == 0,
                            false_edited=metrics['forced']['0.01']['wrong'] <= 1)
        result['gate'] = dict(checks=criteria, passed=all(criteria.values()))
    return dict(metadata={k:v for k,v in meta.items() if k != 'rows'}, groups=grouped)


def run(folder, tokenizer, out, *, rating_file=None):
    meta, tok, questions, records = load(folder, tokenizer)
    if rating_file is None:
        data = packet(records, questions)
    else:
        data = evaluate(meta, records, ratings(rating_file), tok)
        data.update(ratings_sha256=digest(rating_file), run_sha256=digest(folder/'run.json'))
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print('Checked 18 answers;', 'ratings required' if rating_file is None else 'aggregates written')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('folder', 'tokenizer', 'out'):
        p.add_argument(name, type=Path)
    p.add_argument('--rating-file', type=Path)
    run(**vars(p.parse_args()))
