"""Mechanically apply the P8d-L blind editor's single-word decisions without tuning."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import gammaincc
from tokenizers import Tokenizer

from research.diffusion.align import digest
from research.prose_race.context_pilot import THRESHOLD
from research.prose_token.fit import TOKENIZER
from wassermark.local_race import LocalRace
from wassermark.wordcode import lexical_text, MIN_WORDS


def measure(row, path, reader):
    scored = reader.detect(path)
    if row['mode'] == 'presence':
        p = float(gammaincc(scored['units'], scored['s1'])) if scored['count'] >= MIN_WORDS else 1.
        direction = scored['s1'] > scored['s0']
        return dict(units=scored['units'], p=p, direction=direction, ok=p <= THRESHOLD, one=p <= .01)
    p = scored['p']
    direction = row['bit'] == scored['guess']
    return dict(units=scored['units'], p=p, direction=direction,
                ok=p <= THRESHOLD and direction, one=p <= .01 and direction)


def run(args):
    if digest(args.tokenizer) != TOKENIZER:
        raise ValueError('Unexpected tokenizer')
    review = json.loads(Path(__file__).with_name('local_blind_review.json').read_text())
    path = args.source/'blind_all.json'
    if not review['blind'] or digest(path) != review['source_sha256']:
        raise ValueError('Unverified blind review')
    tok = Tokenizer.from_file(str(args.tokenizer))
    blind = json.loads(path.read_text())
    actual = [json.loads((args.source/f'{i:02}-marked.json').read_text()) for i in range(1, 12, 2)]
    actual += [json.loads((args.source/f'{i:02}-presence.json').read_text()) for i in (1, 3)]
    result, totals = [], {}
    for trial, ix in enumerate(np.random.default_rng(74472).permutation(len(actual))):
        row, notes = actual[ix], review['reviews'][trial]
        if (notes['trial'] != trial or blind[trial]['trial'] != trial
                or row['text'] != blind[trial]['text']):
            raise ValueError('Wrong permutation')
        old, new = lexical_text(notes['old']), lexical_text(notes['new'])
        words = lexical_text(row['text']).split()
        if words.count(old) != 1 or len(new.split()) != 1 or new == old:
            raise ValueError('Unusable one-word replacement')
        changed = list(words)
        changed[changed.index(old)] = new
        reader = LocalRace(tok, np.random.default_rng([8, row['public_key_number']]).bytes(32))
        base = measure(row, row['text'], reader)
        now = measure(row, ' '.join(changed), reader)
        if base['p'] != row['p'] or base != measure(row, ' '.join(words), reader):
            raise ValueError('Retyping mismatch')
        result.append(dict(trial=trial, question=row['index'], mode=row['mode'], base=base, now=now))
    for mode in ('marked', 'presence'):
        subset = [r for r in result if r['mode'] == mode]
        scores = {stage: {key: sum(r[stage][key] for r in subset) for key in ('one', 'ok', 'direction')}
                  for stage in ('base', 'now')}
        scores['changed_width'] = sum(r['base']['units'] != r['now']['units'] for r in subset)
        scores['quality'] = {key: sum(review['reviews'][r['trial']][key] for r in subset)
                             for key in review['counts']}
        totals[mode] = scores
    return dict(rows=result, summary=totals, blind_sha256=review['source_sha256'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('tokenizer', 'source', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(run(args), indent=2, allow_nan=False)+'\n')
