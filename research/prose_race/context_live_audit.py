"""Reproduce the P8c/P8d scores and all held one-word interventions, without model calls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

import numpy as np
from scipy.special import gammaincc
from tokenizers import Tokenizer

from research.diffusion.align import digest
from research.prose_race.context import AddressBook
from research.prose_race.context_fast import frozen_visible
from research.prose_race.context_pilot import THRESHOLD
from research.prose_race.context_swap import KIND, Swaps
from research.prose_token.fit import TOKENIZER
from wassermark.local_race import LocalRace
from wassermark.projected_race import ProjectedRace
from wassermark.wordcode import MIN_WORDS, lexical_text

ROOT = Path(__file__).parent
EDITS = ('original', 'delete', 'insert')+KIND


def variants(text, name, swap):
    words = text.split()
    if name == 'original':
        yield text
        return
    if name == 'insert':
        for i in range(len(words)+1):
            yield ' '.join(words[:i]+['the']+words[i:])
        return
    for i, word in enumerate(words):
        if name == 'delete':
            yield ' '.join(words[:i]+words[i+1:])
        else:
            option, _ = swap.alternate(word, i > 0, name)
            if option is not None:
                yield ' '.join(words[:i]+[option]+words[i+1:])


def validate(text, row, reader):
    typed = lexical_text(text)
    score = reader.detect(text)
    if score != reader.detect(typed.upper().replace(' ', ' ,!   ')):
        raise ValueError('Retyping failed')
    if row['mode'] == 'presence':
        p = float(gammaincc(score['units'], score['s1'])) if score['count'] >= MIN_WORDS else 1.
        if (row['p'], row['count'], row['units']) != (p, score['count'], score['units']):
            raise ValueError('Presence score mismatch')
    elif any(v != row[k] for k, v in score.items()):
        raise ValueError('Binary score mismatch')
    return typed


def scored(typed, reader, bit, swap):
    result = {}
    for edit in EDITS:
        readings = [reader.detect(line) for line in variants(typed, edit, swap)]
        success = [r['p'] <= THRESHOLD and r['guess'] == bit for r in readings]
        one = [r['p'] <= .01 and r['guess'] == bit for r in readings]
        result[edit] = dict(n=len(readings), correct=sum(success), correct_one=sum(one),
                            app=statistics.mean(success), standalone=statistics.mean(one),
                            all=all(success))
    return result


def summarize(rows):
    by_view = {}
    for name in EDITS:
        stats = [r[name] for r in rows]
        passed = [r[name] for r in rows if r['original']['all']]
        report = dict(sites=sum(r['n'] for r in stats), fully_correct=sum(r['all'] for r in stats),
                      app=statistics.mean(r['app'] for r in stats),
                      standalone=statistics.mean(r['standalone'] for r in stats),
                      original_n=len(passed))
        report['app_conditional'] = statistics.mean(r['app'] for r in passed) if passed else None
        report['all_conditional'] = statistics.mean(r['all'] for r in passed) if passed else None
        by_view[name] = report
    return dict(questions=rows, summary=by_view)


def totals(rows):
    result = {k: sum(row[k] for row in rows) for k in ('n_tokens', 'calls', 'count', 'units',
        'races', 'retained', 'active', 'cpu', 'wall', 'classes', 'broken', 'at_limit')}
    result.update(n=len(rows), at_1pct=sum(r['p'] <= .01 for r in rows),
                  at_01pct=sum(r['p'] <= .001 for r in rows), peak_kib=max(r['peak_kib'] for r in rows),
                  direction=sum(r['guess'] == r['bit'] for r in rows),
                  right_1pct=sum(r['matched'] for r in rows),
                  right_01pct=sum(r['matched_strict'] for r in rows),
                  right_app=sum(r['p'] <= THRESHOLD and r['guess'] == r['bit'] for r in rows))
    return result


def audit_control(root, tok):
    old = root/'fast1'
    review = json.loads((ROOT/'fast_blind_review.json').read_text())
    if not review['blind'] or digest(old/'blind.json') != review['source_sha256']:
        raise ValueError('Unaudited old review order')
    result = {}
    for group, source in [('fast1', 'fast1.json'), ('fast_raw', 'fast_raw.json'),
                          ('quality', 'fast_quality.json')]:
        measurements = root/group/'measurements.json'
        data = json.loads(measurements.read_text())
        baseline = json.loads((ROOT/source).read_text())
        rows = data['rows']
        stable = lambda row: {k: v for k, v in row.items() if k not in ('wall', 'cpu', 'peak_kib')}
        if ([stable(r) for r in rows] != [stable(r) for r in baseline['rows']]
                or data['prompts_sha256'] != baseline['prompts_sha256']):
            raise ValueError('Aggregate input mismatch')
        key = np.random.default_rng([8, 2027]).bytes(32)
        reader = ProjectedRace(tok, key)
        for row in rows:
            mode = row.get('mode', 'left')
            item = json.loads((root/group/f"{row['index']:02}-{mode}.json").read_text())
            validate(item.pop('text'), dict(row, mode=mode), reader)
            if item != row:
                raise ValueError('Per-response metrics mismatch')
            if mode == 'raw':
                frozen_visible(root/'raw_trace'/f"{row['index']:02}-raw.npz", row)
        for mode in ('marked', 'plain', 'raw', 'left'):
            subset = [r for r in rows if r.get('mode', 'left') == mode]
            if subset:
                result[mode] = totals(subset)
        if group == 'fast1':
            order = np.random.default_rng(74471).permutation(len(rows))
            for mode in ('marked', 'plain'):
                subset = [r for r in review['reviews'] if rows[order[r['trial']]]['mode'] == mode]
                if len(subset) != 6:
                    raise ValueError('Incorrect review count')
                result[mode]['quality'] = {field: sum(int(r[field]) for r in subset)
                                           for field in review['counts']}
    return result


def audit_local(root, tok, swap):
    key = np.random.default_rng([8, 2027]).bytes(32)
    result = {}
    for group, cls in [('fast1', ProjectedRace), ('local', LocalRace)]:
        reader = cls(tok, key)
        scores = []
        for i in range(1, 12, 2):
            row = json.loads((root/group/f'{i:02}-marked.json').read_text())
            if row['seed'] != 10500+i or row['bit'] != 1-i//2 % 2:
                raise ValueError('Off-protocol settings')
            typed = validate(row['text'], row, reader)
            scores.append(dict(index=i, **scored(typed, reader, row['bit'], swap)))
        result[group] = summarize(scores)
    info = json.loads((root/'local'/'measurements.json').read_text())
    trace = []
    for row in info['rows']:
        path = root/'local_trace'/f"{row['index']:02}-marked.npz"
        frozen_visible(path, row)
        trace.append(dict(index=row['index'], sha256=digest(path)))
    result['traces'] = trace
    result['measurements'] = info
    result['totals'] = totals(info['rows'])
    records = json.loads((root/'local'/'presence.json').read_text())
    if records['blind_all_sha256'] != digest(root/'local'/'blind_all.json'):
        raise ValueError('Unverified blind file')
    presence = LocalRace(tok, np.random.default_rng([8, 2028]).bytes(32))
    for row in records['rows']:
        item = json.loads((root/'local'/f"{row['index']:02}-presence.json").read_text())
        validate(item.pop('text'), row, presence)
        if item != row:
            raise ValueError('Presence aggregate mismatch')
    result['integration'] = records
    result['delta'] = {edit: result['local']['summary'][edit]['app']
                        -result['fast1']['summary'][edit]['app'] for edit in EDITS}
    result['statistical_gate'] = (result['totals']['right_1pct'] >= 3
        and result['totals']['right_app'] >= 2 and result['delta']['delete'] >= .1
        and result['delta']['different'] >= .1)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'tokenizer', 'corpus', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--control', action='store_true')
    args = p.parse_args()
    if digest(args.tokenizer) != TOKENIZER:
        raise ValueError('Unexpected tokenizer')
    tok = Tokenizer.from_file(str(args.tokenizer))
    if args.control:
        data = audit_control(args.root, tok)
    else:
        data = audit_local(args.root, tok, Swaps(AddressBook.load(tok, args.corpus)))
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
