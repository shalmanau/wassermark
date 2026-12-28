"""Generate deterministic one-word tests. Never read or save demo inputs or key."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from wassermark.wordcode import lexical_text


def changes(text):
    words = lexical_text(text).split()
    if len(words) < 3:
        raise ValueError('too short to edit')
    yield 'clean', None, text
    yield 'typed', None, '   '.join(words).upper()
    ru = re.search('[а-я]', ' '.join(words)) is not None
    for fraction in (10,30,50,70,90):
        i = len(words)*fraction//100
        token = 'например' if ru else 'perhaps'
        if token==words[i]:
            token = 'вероятно' if ru else 'maybe'
        for name, head, body in [('sub',1,[token]),('del',1,[]),('ins',0,[token])]:
            yield f'{name}_{fraction}',i,' '.join(words[:i]+body+words[i+head:])


def process(directory, short_id, style, glob):
    for p in sorted(directory.glob(glob)):
        row = json.loads(p.read_bytes())
        q = int(row['question'])
        group = f'{short_id}-{q:02}'
        if 'text' not in row:
            raise ValueError(f'Missing text in {p}')
        for edit,where,text in changes(row['text']):
            yield dict(id=group+'-'+edit,group=group,scheme=style,edit=edit,position=where,
                       bit=row['generator']['bit'],key=row.get('key',2027),text=text)


def generate(small, large, out, local=None):
    rows = list(process(small,'ar','absolute','*-marked.json'))
    rows.extend(process(large,'ar4','absolute','*-detailed.json'))
    if len(rows) != 16*17:
        raise ValueError('missing rows')
    if local:
        rows.extend(process(local,'ar4local','local','*-detailed.json'))
    if len(rows) != len({r['id'] for r in rows}):
        raise ValueError('duplicate ids')
    out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    print(len(rows), 'rows')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['small','large','out']:
        p.add_argument(name,type=Path)
    p.add_argument('--local',type=Path)
    generate(**vars(p.parse_args()))
