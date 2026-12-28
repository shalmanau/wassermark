"""C2. Editor-specified admissibility before scoring. No text goes into results."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

from research.prose_context.prepare import XML_SHA, checked_rows, digest, fetch_xml, write_json
from wassermark.encoders import OPUS_RU

MT_SHA = 'd15fa58c6bc3efd3629c1b6b86d9aa6d15d2751a4620aa4cdd7eed7b5cbe583b'


@dataclass(frozen=True)
class Editorial:
    name: str
    document: str
    fixed: tuple
    # In each group retain k distinct, whole details. Always maintain source order.
    quotas: tuple
    implies: tuple = ()
    together: tuple = ()
    excludes: tuple = ()
    needs_one: tuple = ()

    def admits(self, ids):
        s = set(ids)
        if any(i in s and j not in s for i, j in self.implies):
            return False
        if any(0 < len(s.intersection(g)) < len(g) for g in self.together):
            return False
        return not any(set(g) <= s for g in self.excludes) and all(
            s.intersection(g) for g in self.needs_one)

    def summaries(self):
        universe = [*self.fixed, *(i for _, ids in self.quotas for i in ids)]
        if len(set(universe)) != len(universe) or min(universe) != self.fixed[0]:
            raise ValueError('bad or missing lead')
        out = []
        for pick in product(*(combinations(ids, k) for k, ids in self.quotas)):
            ids = tuple(sorted([*self.fixed, *(i for group in pick for i in group)]))
            if self.admits(ids):
                out.append(ids)
        if not out or len(set(out)) != len(out) or any(set(row)-set(universe) for row in out):
            raise ValueError('invalid paths')
        if set().union(*out) != set(universe):
            raise ValueError(f'unavailable alternatives in {self.name}')
        return sorted(out)


NEWS = (
    Editorial('science', 'belta.by.76941', (1, 12),
              ((3, (2, 3, 4, 5, 6, 8, 10, 11)), (2, (13, 14, 15, 16))),
              implies=((10, 8), (11, 8)), needs_one=((13, 14),)),
    Editorial('agriculture', 'ogirk.ru.8560', (1, 2, 8, 16, 22),
              ((2, (3, 5, 6, 7)), (1, (9, 10, 11, 13, 14, 15)), (1, (17, 19, 20))),
              excludes=((5, 7),)),
    Editorial('schools', 'ogirk.ru.8559', (1, 2, 10, 16, 17),
              ((2, (3, 5, 6, 7, 8, 9)), (2, (11, 12, 14, 15))),
              implies=((6, 5),)),
    Editorial('crossing', 'rfi-russian.5562', (1, 4, 13, 17),
              ((2, (2, 3, 5, 6, 7, 12)), (1, (16, 18, 19, 20)))),
    Editorial('permits', 'gazeta.ru.34404', (2, 7, 11, 12, 16, 21),
              ((3, (8, 9, 13, 14, 15, 17, 19, 20)),),
              implies=((20, 19),), excludes=((8, 9), (13, 14, 15))),
    Editorial('protests', 'interfax.56858', (1, 2, 11),
              ((4, (3, 4, 5, 6, 9, 10, 12, 13, 14, 15)),),
              implies=((9, 5), (13, 12)), together=((5, 6),),
              needs_one=((3, 4, 5, 6, 9, 10), (12, 13, 14, 15))),
    Editorial('event', 'bbc-russian.10085', (4, 5, 13),
              ((3, (6, 10, 14, 15, 16, 17, 18)),),
              implies=((18, 17),), together=((15, 16),)),
    Editorial('market', 'versia.ru.35881', (1, 3, 4),
              ((5, (5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16)),),
              implies=((10, 9),), together=((9, 11, 12), (15, 16))),
)


def inventory():
    out = {}
    for plan in NEWS:
        rows = plan.summaries()
        choices = sorted(set().union(*rows))
        points = [sorted(set.intersection(*map(set, rows))), len(rows[0]), len(choices), len(rows)]
        out[plan.name] = dict(zip(('common', 'length', 'unique', 'variants'), points, strict=True))
    return out


def load(directory):
    docs = ET.parse(fetch_xml(directory)).findall(".//doc[@domain='news']")
    by_id = {doc.attrib['id']: doc for doc in docs}
    articles = []
    for plan in NEWS:
        doc = by_id[plan.document]
        if doc.attrib['origlang'] != 'ru':
            raise ValueError('expected Russian original')
        ids = [row.attrib['id'] for row in doc.findall('src/p/seg')]
        texts = {name: checked_rows(doc, name_in_xml, ids)
                 for name, name_in_xml in [('ru', 'src'), ('ref', "ref[@translator='refA']"),
                                           ('mt', "hyp[@system='GPT4-5shot']")]}
        positions = sorted(set().union(*plan.summaries()))
        if any(not channel[i] for channel in texts.values() for i in positions):
            raise ValueError(f'{plan.name} has an empty translation')
        articles.append((plan, texts, positions))
    return articles


def private(path):
    if Path(__file__).resolve().parents[2] in path.resolve().parents:
        raise ValueError('Caches must remain outside the repository')
    path.mkdir(parents=True, exist_ok=True)
    return path


def translate(directory, model):
    if digest(model/'pytorch_model.bin') != MT_SHA:
        raise ValueError('Unexpected Marian weights')
    articles = load(private(directory))
    versions = sorted(set(texts['ref'][i] for _, texts, ids in articles for i in ids),
                      key=lambda x: (len(x), x))
    if len(versions) > 150:
        raise ValueError('translation budget exceeded')
    header = dict(source=XML_SHA, revision=OPUS_RU[1], weights=MT_SHA, greedy=True,
                  batch=12, max_new=128,
                  references=hashlib.sha256(json.dumps(versions).encode()).hexdigest())
    path = directory/'back.json'
    if path.exists():
        saved = json.loads(path.read_text())
        if saved['header'] != header:
            raise ValueError('incompatible cache')
    else:
        saved = dict(header=header, outputs={}, cpu_s=0., truncated=0, near_limit=0)
    if len(saved['outputs']) < len(versions):
        import torch
        from wassermark.encoders import Translator
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        bridge = Translator(model)
        for pos in range(len(saved['outputs']), len(versions), header['batch']):
            inputs = versions[pos:pos+header['batch']]
            tic = time.process_time()
            back = bridge.translate(inputs, batch_size=header['batch'],
                                    max_new_tokens=header['max_new'], beams=1)
            saved['cpu_s'] += time.process_time()-tic
            saved['truncated'] += sum(len(x)>256 for x in bridge.tokenizer(inputs).input_ids)
            saved['near_limit'] += sum(len(x)>=header['max_new'] for x in
                                      bridge.tokenizer(text_target=back).input_ids)
            if any(not x for x in back):
                raise ValueError('empty output')
            saved['outputs'].update(zip(inputs, back, strict=True))
            write_json(path, saved)
            print(len(saved['outputs']), '/', len(versions), round(saved['cpu_s'], 2), flush=True)
    if set(saved['outputs']) != set(versions):
        raise ValueError('translation cache incomplete')
    return saved


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--marian', type=Path)
    args = parser.parse_args()
    print(json.dumps(inventory(), indent=2))
    if args.cache:
        if args.marian:
            translate(args.cache, args.marian)
        else:
            load(private(args.cache))
