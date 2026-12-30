"""Exploratory follow-up fixed in REFINE.md after the initial S95 pilot."""
from collections import Counter, defaultdict
from hashlib import sha256
import argparse
import json
from pathlib import Path
from random import Random

from .bench import (
    CORPUS_SHA, EDITS, EDITOR_SHA, KINDS, _Sketch, _edits,
    capacity, damage, decode, encode, old, unpack,
)

LEXICAL_SHA = '873304bd5fe9752cddabe27c70bb3cb580fa6602d3df2cf9733fe8ec4b6d7379'


def local(docs, lexical):
    assert sha256(lexical.read_bytes()).hexdigest() == LEXICAL_SHA
    source = json.loads(lexical.read_bytes())
    out = {}
    for doc in docs[:6]:
        sentences = doc['sentences']
        offsets, index = [], 0
        for sentence in sentences:
            offsets.append(index)
            index += len(sentence) + 1
        p = old._pieces(' '.join(sentences))
        edits = []
        for r in source:
            if r['doc'] != doc['id']:
                continue
            assert sentences[r['i']] == r['s']
            offset = offsets[r['i']]
            edits.append(old.Edit(offset+r['start'], offset+r['end'], r['b']))
        row = dict(n=len(edits))
        for kind in KINDS:
            opts, _ = old._options(p, _Sketch(p, kind=kind), edits, old.WIDTH)
            row[kind] = dict(bits=round(capacity(opts), 4), options=len(opts))
        out[doc['id']] = row
    return out


def extra(docs):
    assert sha256(EDITS.read_bytes()).hexdigest() == EDITOR_SHA
    changes = unpack(docs)
    out = {}
    for kind in ('min1', 'min2'):
        for level in (0, 7):
            rng = Random(9501)
            rows = out[f'{kind}_{level}'] = {}
            for doc in docs:
                if doc['id'] not in changes:
                    continue
                text, edits = _edits(doc, changes[doc['id']])
                row = rows[doc['id']] = dict(messages=[], attacks=defaultdict(Counter))
                for message in ('5', 'h', 'Я', 'hu'):
                    packet = encode(text, message, edits, kind=kind, level=level)
                    if packet is None:
                        continue
                    assert decode(packet.text, kind=kind).message == message
                    row['messages'].append(message)
                    if row['attacks']:
                        continue
                    for typ, repeated, broken in damage(packet.text, doc['lang'], rng):
                        found = decode(broken, kind=kind)
                        if found is None:
                            state = 'miss'
                        elif found.message != message:
                            state = 'wrong_' + ('list' if found.rank else found.channel)
                        else:
                            state = 'list' if found.rank else 'direct'
                        row['attacks'][typ][state] += 1
                        if repeated:
                            row['attacks'][typ+'_repeated'][state] += 1
            print(kind, level, sum(len(r['messages']) for r in rows.values()), flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus', type=Path)
    parser.add_argument('lexical', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    assert sha256(args.corpus.read_bytes()).hexdigest() == CORPUS_SHA
    docs = json.loads(args.corpus.read_bytes())
    result = dict(local=local(docs, args.lexical), messages=extra(docs))
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
