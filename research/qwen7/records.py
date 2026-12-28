"""Reconcile the six-question pilots without leaking any of the generated texts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from research.walsh_clock.answers import check, digest, lines, TOKENIZER
from research.walsh_clock.r2s import FROZEN, KEYS, SYSTEM, parameters

ARMS = ('plain', 'local', 'local8', 'local16', 'clockmark')
FAMILIES = ('ar', 'fast')
PROMPTS = (541, 430, 413, 692, 518, 430)
CONTROL = Path(__file__).resolve().parents[1]/'walsh_clock/controls.json'


def _record(tokenizer, row, question, i, arm, family, limit):
    n = len(row['ids'])
    raw = tokenizer.decode(row['ids']).strip()
    clean = raw.rstrip('\ufffd')
    check(row['source']==question['source'] and row['arm']==arm and row['model']==family and
          row['key']==KEYS[i%3] and row['seed']==97700+i and
          row['tokens']==n<=limit and row['capped']==(n==limit) and
          row['prompt_tokens']==PROMPTS[i] and clean==row['text'] and '\ufffd' not in clean and
          row['incomplete_utf8']==(clean!=raw) and n<=row['decisions']<=limit and
          row.get('instruction','long')=='long', 'R2 record mismatch')
    if arm in ('local8','local16'):
        check((row['kind'], row['bits'], row['payload']) == parameters(arm, i)
              and 0 <= row['aligned'] <= row['raced'] <= row['decisions'], 'R2 payload mismatch')
    if limit==512:
        check(row['scale']=='7B' and row['instruction']=='long'
              and row['block_width']==(PROMPTS[i]+limit+31)//32*32, 'Wrong R2-7 context')
        if arm not in ('local8','local16'):
            check((row['kind'], row['bits'], row['payload']) == (arm, 0, None), 'Unexpected payload')


def _small(folder, r2l, family, digests):
    control = json.loads(CONTROL.read_text())[family]
    paths = dict(r2s=folder/(family+'.jsonl'), r2l=r2l/(family+'.jsonl'))
    for tag, path in paths.items():
        digests[family+'_'+tag] = digest(path)
        check(digests[family+'_'+tag] == control[tag], 'Different 1.5B pilot')
    records = [r for r in lines(paths['r2s']) if r['arm'] in ('plain','local8','local16')]
    extra = [r for r in lines(paths['r2l']) if r['instruction']=='long']
    a, b = ([r for r in group if r['arm']=='plain'] for group in (records, extra))
    check(len(a)==len(b)==6 and all(all(x[k]==y[k] for k in ('source','seed','key','text','ids'))
                                  for x, y in zip(a,b)), 'Plain controls disagree')
    records.extend(r for r in extra if r['arm'] in ('local','clockmark'))
    return records


def _large(folder, meta, family, questions, digests):
    from research.qwen7.split import MODELS, SOURCES
    path = folder/(family+'.jsonl')
    records = lines(path)
    digests[family] = digest(path)
    spec = meta['models'][family]
    model = MODELS[family]
    widths = [(n+512+31)//32*32 for n in PROMPTS]
    check(meta['data']==FROZEN and meta['system']==SYSTEM and meta['arms']==list(ARMS)
          and meta['keys']==list(KEYS) and (meta['limit'],meta['temp'],meta['top'],
          meta['threshold'],meta['subblock'],meta['dtype'])==(512,.85,64,.90,8,'float16')
          and spec['n']==len(records)==30 and spec['name']==model and spec['family']==family
          and spec['revision']==SOURCES[model]['revision'] and spec['widths']==widths
          and spec['cache']==dict(n=28,length=33 if family=='ar' else 32)
          and spec['tensors']==339 and spec['weights']==[7773383680,7457849344]
          and spec['forwards']==sum(r['forwards'] for r in records)
          and len(spec['devices'])==2, 'R2-7 metadata mismatch')
    if 'cleared' in spec:
        check(len(spec['cleared'])==2 and max(d['allocated'] for d in spec['cleared'])<=2**30,
              'Incomplete GPU release')
    else:
        check(family in meta.get('recovery',{}).get('released_unknown',[]) and
              len(meta.get('sessions',[])) in (1,2) and meta['recovery']['manifest']['completed'][family]==30,
              'Missing GPU release outside a documented interruption')
    expected = [(q['source'], arm) for i,q in enumerate(questions)
                for arm in np.random.default_rng([77221,i]).permutation(ARMS).tolist()]
    check(expected==[(r['source'],r['arm']) for r in records], 'R2-7 trial order mismatch')
    return records


def load(tokenizer, data, folder, r2l=None):
    """Use --r2l for the older R2S + R2L pilot. Otherwise expect a complete R2-7 run."""
    check(digest(tokenizer)==TOKENIZER and digest(data)==FROZEN, 'Different tokenizer or inputs')
    tok = Tokenizer.from_file(str(tokenizer))
    questions = lines(data)
    limit = 384 if r2l is not None else 512
    meta = {} if r2l is not None else json.loads((folder/'run.json').read_text())
    digests = dict(tokenizer=TOKENIZER, questions=FROZEN)
    if meta:
        digests['run'] = digest(folder/'run.json')
    results = {}
    for family in FAMILIES:
        records = (_small(folder,r2l,family,digests) if r2l is not None else
                   _large(folder,meta,family,questions,digests))
        by = {(r['source'],r['arm']):r for r in records}
        check(len(by)==len(records)==len(ARMS)*len(questions)==30, 'Missing R2 rows')
        for arm in ARMS:
            for i, question in enumerate(questions):
                row = by[question['source'], arm]
                _record(tok, row, question, i, arm, family, limit)
                results[family,arm,i] = row
    return tok, questions, results, dict(limit=limit,sha256=digests,metadata=meta)
