"""One fixed transfer condition per authentic example. Held-out only after screen."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from research.rewriting.generate import split
from .alias_edit import transform
from .span_data import partition, documents
from .span_screen import verify
from .span_text import render


MODES = ('Clean','Sibling','PAWS','DE')


def audit(root, rows):
    folder = root/'blind'
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(221804)
    mapping = [(int(i), mode) for i in rng.choice(len(rows), 4, replace=False) for mode in MODES]
    rng.shuffle(mapping)
    pack = [dict(id=j, text=rows[i][mode]) for j, (i,mode) in enumerate(mapping)]
    (folder/'input.json').write_text(json.dumps(pack, indent=2, ensure_ascii=False)+'\n')
    shutil.copyfile(Path(__file__).with_name('SPAN_RUBRIC.md'), folder/'RUBRIC.md')
    (root/'correspondence.json').write_text(json.dumps(mapping, indent=2)+'\n')


def run(root, models):
    verify(root)
    parts, source = partition(root, heldout=True)
    rows = documents(parts['test'], True)
    all_queries = [q for row in rows for q in row['query']]
    for_translation = [s for row in rows for s in split(row['Clean'])]
    de, de_meta = transform(for_translation, models, root, 'DE')
    rewrites, rewrite_meta = transform(all_queries, models, root, 'PAWS')
    for row in rows:
        row['edited_query'] = [rewrites[q] for q in row['query']]
        row['PAWS'] = render(row['edited_query'])
        row['DE'] = ' '.join(de[s] for s in split(row['Clean']))
    data = dict(protocol='7ed216b', sources=source, translation=de_meta, rewrite=rewrite_meta,
                rows=rows)
    (root/'edited.json').write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n')
    audit(root, rows)
    print('quality pack ready', root/'blind', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('models', type=Path)
    run(**vars(parser.parse_args()))
