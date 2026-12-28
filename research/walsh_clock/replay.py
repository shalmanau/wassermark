"""Fixed-logit S5 feasibility. A concatenated trajectory is not a coherent generated text."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.special import gammaincc
from tokenizers import Tokenizer

from research.clock_race.frozen import versions
from research.diffusion.align import digest
from research.prose_race.availability import Document, documents, verify
from research.prose_race.context_fast import frozen_visible
from wassermark.clock_race import Classes
from wassermark.walsh_clock import B, Q, SPECTRUM, WalshClock, decide, fwht, scores, tail
from wassermark.wordcode import MIN_WORDS, words

SEED = 55031
LEVELS = (.01, .001)
VIEWS = ('clean', 'typed', 'forced', 'delete', 'drop10')
ROOT = Path(__file__).parents[1]


def inputs(tokenizer, trace, extended):
    manifest = json.loads((ROOT/'clock_race/frozen.json').read_text())['sha256']
    checks = {'trace':verify(trace), 'tokenizer':digest(tokenizer)}
    reference = json.loads((ROOT/'prose_race/fast_raw.json').read_text())
    long = []
    for row in reference['rows']:
        path = extended/f"{row['index']:02}-raw.npz"
        checks[path.name] = digest(path)
        long.append(frozen_visible(path, row))
    if checks != manifest:
        raise ValueError('Saved data differs from T1')
    datasets = [('ar', documents(trace,'ar')), ('fast', documents(trace,'fast')), ('long', long)]
    if [sum(len(d.ids) for d in ds) for _, ds in datasets] != [349, 568, 415]:
        raise ValueError('Wrong number of decisions')
    groups = []
    for name, ds in datasets:
        # Force the common temperature for long Fast too, ignoring the adaptive override.
        data = [(d.ids, Document.distribution(d, .9, 64), np.argsort(d.steps,kind='stable')) for d in ds]
        groups.append((name, data))
    return groups, checks


def decode_prefix(tok, pieces, length):
    visible, chunks = [], []
    for piece in pieces:
        keep = piece[:length-len(visible)]
        chunks.append(tok.decode(keep, skip_special_tokens=False))
        visible.extend(keep)
        if len(visible) == length:
            break
    if len(visible) != length:
        raise ValueError('Too few visible decisions')
    return ' '.join(chunks), visible


def rank(rows):
    basis = {}
    for value in rows.ravel():
        x = int(value)
        while x:
            col = x.bit_length()
            if col not in basis:
                basis[col] = x
                break
            x ^= basis[col]
    return len(basis)


def dependence(rows, bits):
    """Fixed-address, random-offset pair correlations for every nonzero displacement."""
    n = len(rows)
    if not n:
        return dict(rank=0, maximum=1., rms=1., correlated=1.)
    a = np.zeros((n, Q), dtype=np.uint16)
    for j in range(B):
        h = 1 << j
        a[:, h:2*h] = a[:, :h] ^ rows[:, j, None]
    coeff = SPECTRUM**2
    coeff[0] = 0
    table = np.zeros(1 << bits, dtype=np.int64)
    np.add.at(table, a.ravel(), np.broadcast_to(coeff, a.shape).ravel())
    rho = fwht(table)[1:]/(n*coeff.sum())
    return dict(rank=rank(rows), maximum=float(rho.max()), rms=float(np.sqrt((rho**2).mean())),
                correlated=float(np.mean(rho > .25)))


def iid_reference(sender, counts, true_score, num_words):
    """Conditional expected outcome under independent full message tables, no FWHT."""
    n, m, size = sum(counts.values()), sender.message, 1 << sender.bits
    p = tail(n, true_score)
    next_p = tail(n, true_score+1)
    exact = (1-p)**m * (1-next_p)**(size-1-m)
    f = -math.fsum(math.log1p(-sender.uniform(c, i)) for c, freq in counts.items()
                   for i in range(freq))
    gamma = float(gammaincc(n, f)) if n else 1.
    real = (1-gamma)**(size-1) if n else float(m == 0)
    d = dict(discrete=exact, continuous=real)
    for alpha in LEVELS:
        d[f'discrete_{alpha}'] = exact if size*p <= alpha and num_words >= MIN_WORDS else 0.
        d[f'continuous_{alpha}'] = real if size*gamma <= alpha and num_words >= MIN_WORDS else 0.
    return d


def read(reader, text, count=None):
    """Reader has no message. The true answer will only be consulted for evaluation."""
    tic = time.process_time_ns()
    num_words = len(words(text))
    counts = reader.classes.histogram(text) if count is None else count
    symbols, rows = reader.tables(counts)
    values = scores(symbols, rows, reader.bits)
    decision = decide(values, units=len(symbols), types=len(counts), count_words=num_words)
    ms = (time.process_time_ns()-tic)/1.e6
    return counts, num_words, symbols, rows, values, decision, ms


def trial(classes, group, data, bits, repeat, mirror=False):
    seeds = np.random.SeedSequence([SEED, group, bits, repeat]).spawn(4)
    field, payload, coins, edit = [np.random.default_rng(s) for s in seeds]
    key = field.bytes(32)
    message = int(payload.integers(1 << bits))
    sender = WalshClock(classes, key, bits=bits, message=message, mirror=mirror)
    reader = WalshClock(classes, key, bits=bits, mirror=mirror)
    sample = sender.sampler(coins)
    pieces = []
    tic = time.process_time_ns()
    for ids, prob, order in data:
        out = [None]*len(ids)
        for t in order:
            out[t] = sample.draw(prob[t], ids[t])
        pieces.append(out)
    draw_ms = (time.process_time_ns()-tic)/1.e6
    total = sum(map(len, pieces))
    result = {}
    for length in (64, 128, 256, 320, total):
        text, issued = decode_prefix(classes.tok, pieces, length)
        actual = Counter(code for t in issued if (code := classes.code(int(t))))
        if length == total and actual != sample.counts:
            raise AssertionError('Clock count mismatch on the generated sequence')
        original, typed, _, deleted, forced, gone = versions(classes.tok, text, edit)
        found, single, iid = {}, {}, {}
        extra, first = {}, None
        for name, string in zip(VIEWS, (original, typed, forced, deleted, gone), strict=True):
            if name == 'typed':
                # Reuse integer scores only after exact comparison of their complete input.
                if (classes.histogram(string) != first or len(words(string)) != extra['words']):
                    raise AssertionError('A lexical retype changed the reader inputs')
                found[name] = found['clean']
                if not mirror:
                    single[name] = single['clean']
                continue
            counts, nwords, y, a, sums, d, ms = read(reader, string)
            found[name] = d
            if name == 'clean':
                first = counts
                extra = dict(tokens=length, words=nwords, units=d.units, classes=d.types,
                             issued=sum(actual.values()), matched=sum((actual & counts).values()),
                             read_ms=ms, **dependence(a, bits))
                if repeat in (0, 16) and d != reader.detect(text):
                    raise AssertionError('Public and pilot readers disagree')
            if not mirror:
                v = scores(y, a, bits, single=True)
                single[name] = decide(v, units=d.units, types=d.types, count_words=nwords, single=True)
                if name in ('clean', 'forced'):
                    iid[name] = iid_reference(sender, counts, int(sums[message]), nwords)
            if name == 'forced':
                extra['matched_after_edit'] = sum((first & counts).values())
        result[length] = dict(info=extra, detected=found, single=single, independent=iid)
    return dict(message=message, draw_ms=draw_ms, by_length=result)


def summary(observations, messages, bits, key):
    out = {}
    correct_original = np.array([r[key]['clean'].guess == m for r, m in zip(observations, messages)])
    original_p = np.array([r[key]['clean'].p for r in observations])
    for name in VIEWS:
        results = [r[key][name] for r in observations]
        errors = [(r.guess ^ m).bit_count() for r, m in zip(results, messages)]
        exact = np.asarray(errors) == 0
        p = np.array([r.p for r in results])
        metrics = dict(exact=int(exact.sum()), correct_bits=bits*len(errors)-sum(errors),
                       tie=sum(d.tied > 1 for d in results),
                       retained=int((exact & correct_original).sum()))
        for alpha in LEVELS:
            accept = p <= alpha
            start = correct_original & (original_p <= alpha)
            metrics[str(alpha)] = dict(
                accepted=int(accept.sum()), exact=int((accept & exact).sum()),
                wrong=int((accept & ~exact).sum()), refused=int((~accept).sum()),
                started=int(start.sum()), retained=int((accept & exact & start).sum()))
        out[name] = metrics
    return out


def evaluate(classes, name, group, data, bits, start, n, mirror):
    trials = [trial(classes, group, data, bits, i, mirror) for i in range(start, start+n)]
    messages = [row['message'] for row in trials]
    report = dict(draws=n, median_draw_ms=float(np.median([r['draw_ms'] for r in trials])), lengths={})
    for length in trials[0]['by_length']:
        rows = [r['by_length'][length] for r in trials]
        agg = {k:float(np.mean([r['info'][k] for r in rows])) for k in rows[0]['info']}
        agg['deficient'] = sum(r['info']['rank'] < bits for r in rows)
        agg['median_detect_ms'] = float(np.median([r['info']['read_ms'] for r in rows]))
        agg['p95_detect_ms'] = float(np.quantile([r['info']['read_ms'] for r in rows], .95))
        record = dict(means=agg, reader=summary(rows, messages, bits, 'detected'))
        if not mirror:
            record['top_bit'] = summary(rows, messages, bits, 'single')
            record['iid'] = {
                v:{k:float(np.mean([r['independent'][v][k] for r in rows]))
                   for k in rows[0]['independent'][v]}
                for v in rows[0]['independent']}
        report['lengths'][str(length)] = record
    m = report['lengths']['320']['reader']
    print(name, bits, 'mirror' if mirror else 'proposed', n, 'at 320',
          m['clean']['exact'], m['clean']['0.01']['exact'], m['forced']['0.01']['exact'],
          round(report['lengths']['320']['means']['median_detect_ms'], 2), flush=True)
    return report


def decide_gate(groups, stage):
    decision = {}
    for name, group in groups.items():
        m = group['proposed']['lengths']
        result = {}
        for length in ('128', '320'):
            clean = m[length]['reader']['clean']['exact']
            forced = m[length]['reader']['forced']['0.01']
            if stage == 'screen':
                passed = clean >= 8 or forced['exact'] >= 4
            else:
                passed = clean >= 64 and forced['exact'] >= 39 and forced['wrong'] <= 2
            result[length] = passed
        decision[name] = result
    return decision


def save(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def run(args):
    groups, checksums = inputs(args.tokenizer, args.trace, args.extended)
    stage, begin, n = ('expand', 16, 128) if args.screen else ('screen', 0, 16)
    allowed = [8, 16]
    if args.screen:
        prior = json.loads(args.screen.read_text())
        if prior['stage'] != 'screen' or prior['sha256'] != checksums:
            raise ValueError('Pilot provenance mismatch')
        allowed = [int(k) for k, item in prior['by_bits'].items()
                   if any(v['320'] for v in item['gate'].values())]
    cls = Classes(Tokenizer.from_file(str(args.tokenizer)))
    result = dict(stage=stage, start=begin, n=n, sha256=checksums, seed=SEED, by_bits={})
    for bits in allowed:
        item = dict(groups={})
        result['by_bits'][str(bits)] = item
        for i, (name, data) in enumerate(groups):
            by = {}
            item['groups'][name] = by
            for mirror in (False, True):
                by['mirror' if mirror else 'proposed'] = evaluate(cls, name, i, data, bits, begin, n, mirror)
                save(args.out, result)
        item['gate'] = decide_gate(item['groups'], stage)
        save(args.out, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('tokenizer', 'trace', 'extended', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--screen', type=Path)
    run(parser.parse_args())
