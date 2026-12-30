"""Re-run a fixed S97 article with no cached transformations from the experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from wassermark.abstract_code import split
from .data import PROJECT, sources
from .measure import mark, present
from .prepare import models
from .reader import final_reader
from .solver import surface
from .translations import Translations, configure


def digest(s):
    return None if s is None else hashlib.sha256(s.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','root','models','storage','output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--known', type=Path, default=PROJECT/'known.json')
    args = parser.parse_args()
    configure()
    start, cpu = time.perf_counter(), time.process_time()
    docs = sources(args.corpus)
    data = json.loads(args.known.read_text())
    depth = data['depth']
    key, sample = next(iter(data['samples'].items()))
    mode = sample['mode']
    text = surface(docs[key], sample['code'])
    assert digest(text)==sample['sha256']
    reader = final_reader(sample['seed'], sample['bits'])
    fresh = Translations(args.models)
    fresh.prime([text], 0, 'forward')
    english = ' '.join(fresh.t(s) for s in split(text))
    fresh.ensure('u', split(english), 'back')
    reverse = ' '.join(fresh.u(y) for y in split(english))
    actual = dict(clean=text, mt=english, back=reverse)
    fresh.prime(actual.values(), depth if mode!='pivot' else 0, 'read')
    canonical = fresh.canonical(depth)
    forms = {ch:canonical.form(s, mode) for ch,s in actual.items()}
    answers = {ch:mark(form, reader) for ch,form in forms.items()}
    original = models(args.root, None, args.storage)
    cached = present(docs[key], sample['code'], original)
    reference = original.canonical(depth)
    report = dict(id=key, sample=sample, answers=answers, hashes={ch:digest(v) for ch,v in forms.items()},
                  same_surface={ch:(s==cached[ch]) for ch,s in actual.items()},
                  same_representation={ch:(form==reference.form(cached[ch],mode)) for ch,form in forms.items()},
                  new_translations=fresh.metadata(), seconds=time.perf_counter()-start,
                  cpu_seconds=time.process_time()-cpu)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(answers, report['same_surface'], report['same_representation'])


if __name__ == '__main__':
    main()
