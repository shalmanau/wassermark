"""Reconcile D5b and the same four B5a prompts after the blind ballot."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import gammaincc
from tokenizers import Tokenizer

from research.fast_quality.cool import ARMS, BLIND_SEED
from research.paired_prose.evaluate import quality, variants
from research.paired_prose.run import FROZEN, KEY, LIMIT, reader
from research.walsh_clock.answers import check, digest, lines, TOKENIZER
from wassermark.wordcode import MIN_WORDS

B5 = Path(__file__).resolve().parents[1]/'paired_prose/ratings.json'


def grades(path, folder, questions):
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    check(len(rows)==4 and all(len(r)==3 and all(len(z)==2 and set(z)<=set('012') for z in r)
                                for r in rows), 'Expected four lines of three two-digit grades')
    rng = np.random.default_rng(BLIND_SEED)
    answers = json.loads((folder/'blind.json').read_text())
    out = {}
    for i,(scores,packet,q) in enumerate(zip(rows,answers,questions,strict=True)):
        check((packet['question'],packet['answer'],packet['reference'])==
              (q['prompt'],q['answer'],q['support']), 'Prompt mismatch')
        for s,t,arm in zip(scores,packet['candidates'],rng.permutation(ARMS).tolist(),strict=True):
            check(t==json.loads((folder/f'{i}-{arm}.json').read_text())['text'],'Wrong ballot order')
            out[i,arm] = s
    return out


def evaluate(r,tok,row,q,grade):
    raw = tok.decode(row['ids']).strip()
    text = raw.rstrip('\ufffd')
    check(row['source']==q['source'] and row['model']=='fast' and row['key']==KEY and
          row['tokens']==len(row['ids'])<=LIMIT and row['capped']==(len(row['ids'])==LIMIT) and
          text==row['text'] and row['incomplete_utf8']==(text!=raw), 'Wrong D5b transcript')
    if 'units' in row:
        check(0<=row['aligned']<=len(r.ids(text))==row['units'] and
              row['aligned']<=row['raced']<=row['decisions'], 'Wrong D5b visibility')
    qdata = quality(text,q)
    qdata['complete'] = qdata['complete'] and not row['incomplete_utf8']
    stats = defaultdict(list)
    for name,v in variants(text,r):
        if name=='clean' or name.startswith('forced_'):
            z = r.detect(v)
            p = float(gammaincc(z['units'],z['s1'])) if z['count']>=MIN_WORDS and z['units'] else 1.
            stats[name.split('_')[0]].append(p)
    check(len(stats['clean'])==1 and len(stats['forced'])==5,'Wrong number of changes')
    return dict(measures=qdata,grade=grade,original=stats['clean'][0],forced=stats['forced'],row=row)


def summarize(rows):
    check(len(rows)==4, 'Incomplete quality group')
    labels = [r['grade'] for r in rows]
    q = {k:sum(r['measures'][k] for r in rows) for k in ('complete','words','answer','copied','repeated')}
    q.update(n=len(rows),strict=labels.count('22'),failure=labels.count('00'),
             facts=sum(s[0]=='2' for s in labels), language=sum(s[1]=='2' for s in labels),
             pairs=[[labels.count(str(i)+str(j)) for j in range(3)] for i in range(3)])
    metadata = {}
    for field in ('tokens','forwards','seconds','sampler','capped','decisions','unavailable',
                  'raced','aligned','fixed_boundary','grouped','units','raw_entropy'):
        vals = [r['row'].get(field) for r in rows]
        if all(v is not None for v in vals):
            metadata[field] = sum(vals)
    metadata['ms_per_bpe'] = 1.e3*metadata['seconds']/max(metadata['tokens'],1)
    if 'raw_entropy' in metadata and metadata['decisions']:
        metadata['entropy_nats'] = metadata['raw_entropy']/metadata['decisions']
    detected = {}
    for alpha in (.01,.001):
        before = [x['original']<=alpha for x in rows]
        edited = [(a,p<=alpha) for a,r in zip(before,rows) for p in r['forced']]
        detected[str(alpha)] = dict(hits=sum(before),forced=sum(y for _,y in edited),
            started=sum(x for x,_ in edited),retained=sum(x and y for x,y in edited),
            strict_hits=sum(a and z=='22' for a,z in zip(before,labels)))
    return dict(quality=q,usage=metadata,local=detected)


def run(tokenizer,data,folder,ratings,b5,out):
    check(digest(tokenizer)==TOKENIZER and digest(data)==FROZEN, 'Wrong vocabulary or prompts')
    tok = Tokenizer.from_file(str(tokenizer))
    detector = reader(tok,'local',KEY)
    questions = lines(data)[:4]
    labels = grades(ratings,folder,questions)
    meta = json.loads((folder/'run.json').read_text())
    check(meta['data']==FROZEN and meta['arm_order']==list(ARMS)
          and meta['dtype']=='bfloat16' and len(meta['profiles'])==12,
          'Wrong D5b run')
    results = defaultdict(list)
    for (i,arm),entry in zip(((i,a) for i in range(4) for a in
                              np.random.default_rng([55267,i]).permutation(ARMS).tolist()),
                             meta['profiles'],strict=True):
        f = folder/f'{i}-{arm}.json'
        row = json.loads(f.read_text())
        check((entry['index'],entry['arm'],entry['sha256'])==(i,arm,digest(f)) and
              row['arm']==arm and row['seed']==58000+i, 'Wrong D5b order or seed')
        results[arm].append(evaluate(detector,tok,row,questions[i],labels[i,arm]))
    old = {(r['source'],r['arm']):r for r in lines(b5)}
    scores = json.loads(B5.read_text())
    for i,q in enumerate(questions):
        for arm in ('plain','local'):
            row = old[q['source'],arm]
            key = hashlib.sha256(row['text'].encode()).hexdigest()
            matching = {(s['facts'],s['language']) for s in scores[i] if s['sha256']==key}
            check(len(matching)==1,'Ambiguous earlier B5 grade')
            results['B5_'+arm].append(evaluate(detector,tok,row,q,''.join(map(str,matching.pop()))))
    groups = {arm:summarize(rows) for arm,rows in results.items()}
    for arm in ARMS:
        q = groups[arm]['quality']
        conditions = dict(strict=q['strict']>=2,no_failure=q['failure']==0,complete=q['complete']>=3)
        if arm=='local':
            found = groups['local']['local']['0.01']
            conditions.update(drop=q['strict']>=groups['plain']['quality']['strict']-1,
                              clean=found['hits']>=2, forced=found['forced']>=8)
        groups[arm]['gate'] = dict(passed=all(conditions.values()),checks=conditions)
    files = dict(tokenizer=tokenizer,questions=data,metadata=folder/'run.json',
                 ratings=ratings,ballot=folder/'blind.json',b5=b5,b5_ratings=B5)
    result = dict(sha256={k:digest(f) for k,f in files.items()},groups=groups,
                  meta={k:v for k,v in meta.items() if k!='profiles'})
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('tokenizer','data','folder','ratings','b5','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
