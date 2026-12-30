"""One real reference document per carrier. Source and width known at decoding."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import re

import numpy as np

from research.abstract_s84.corpus import BAD, SHA
from wassermark.abstract_code import book, read, split
from wassermark.minilm import MiniLM


def articles(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError('Different snapshot')
    docs = []
    seen = set()
    for i, line in enumerate(path.open(encoding='utf-8')):
        r = json.loads(line)
        s = '\n'.join(r['text'])
        if r['lang'] not in ('en','ru') or BAD.search(s) or s in seen or r['url'] in seen:
            continue
        if sum(s.count(c) for c in '.?!…') < 74:
            continue
        if not 75 <= len(split(s)) <= 96:
            continue
        seen.update((s, r['url']))
        docs.append(dict(id=i, lang=r['lang'], title=r['title'], url=r['url'], source=s))
    groups = [[x for x in docs if x['lang']==lang] for lang in ('ru','en')]
    return (groups[0][:4]+groups[1][:4]+groups[0][4:]+groups[1][4:])[:8]


def receive(source, observed, vectors):
    """Consumes visible text alone, plus a shared original and encoder."""
    original, parts = split(source), split(observed)
    try:
        hit = read(book(len(original)), vectors(parts) @ vectors(original).T, 64)
        return f'{hit.value:016x}'
    except ValueError:
        return None


def replace(text, lang):
    words = list(re.finditer(r'\b[^\W\d_]+\b', text))
    word = words[len(words)//2]
    choices = ('слово','текст') if lang=='ru' else ('word','term')
    token = next(x for x in choices if x!=word[0].lower())
    if word[0].isupper():
        token = token.upper()
    elif word[0][0].isupper():
        token = token.capitalize()
    return text[:word.start()]+token+text[word.end():]


def run(path, model):
    docs = articles(path)
    rng = {s: random.Random(s) for s in (2027,2039,2053)}
    embed = lru_cache(maxsize=256)(MiniLM(model).encode)

    def vectors(parts):
        return np.stack([embed(p) for p in parts])

    for doc in docs:
        source = doc.pop('source')
        sentences = split(source)
        data = vectors(sentences)
        code = book(len(sentences))
        doc.update(n=len(sentences), k=code.k, words=len(source.split()), trials=[])
        for seed, generator in rng.items():
            value = generator.getrandbits(64)
            label = f'{value:016x}'
            ids = code.select(data,value,64)
            text = ' '.join(sentences[i] for i in ids)
            parts = split(text)
            clean = receive(source,text,vectors)
            edit = receive(source,replace(text,doc['lang']),vectors)
            failures = {}
            for j in range(len(parts)):
                prediction = receive(source,' '.join(parts[:j]+parts[j+1:]),vectors)
                if prediction != label:
                    failures[j] = prediction
            doc['trials'].append(dict(seed=seed, message=label, clean=clean, edit=edit,
                                      observed=len(parts), loss_failures=failures,
                                      words=len(text.split()),
                                      success=clean==edit==label and not failures))
        print(doc['id'], doc['n'], sum(t['success'] for t in doc['trials']), flush=True)
    return docs


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('snapshot',type=Path)
    p.add_argument('model',type=Path)
    args = p.parse_args()
    result = run(args.snapshot,args.model)
    Path(__file__).with_name('long.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
