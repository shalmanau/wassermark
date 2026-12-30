"""One-thread local T and U, indexed only by exact phrase and direction."""
import hashlib
import json
from pathlib import Path
import time

from wassermark.abstract_code import split
from wassermark.encoders import Translator, batches
from .reader import Canonical, language, normal


class Translations:
    def __init__(self, models, existing=None, cache=None):
        self.models = models
        self.networks = {}
        self.cache = cache
        self.mapping = {'t':{},'u':{}} if existing is None else {k:dict(v) for k,v in existing.items()}
        self.extra = {'t':{}, 'u':{}}
        self.events = []
        if cache is not None and cache.exists():
            saved = json.loads(cache.read_text())
            self.extra = saved['extra']
            self.events = saved['events']
            for side,data in self.extra.items():
                for text, value in data.items():
                    assert self.mapping[side].setdefault(text, value) == value

    def sync(self):
        if self.cache is not None:
            self.cache.parent.mkdir(exist_ok=True, parents=True)
            tmp = self.cache.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(extra=self.extra, events=self.events), ensure_ascii=False))
            tmp.replace(self.cache)

    def metadata(self):
        return dict(events=self.events, sizes={d:len(table) for d,table in self.mapping.items()},
                    sha256={k:hashlib.sha256(json.dumps(table, sort_keys=True).encode()).hexdigest()
                            for k,table in self.mapping.items()})

    def t(self, text):
        return self.mapping['t'][text]

    def u(self, text):
        return self.mapping['u'][text]

    def canonical(self, limit, parse=split):
        return Canonical(self.t, self.u, limit=limit, parse=parse)

    def ensure(self, side, phrases, stage):
        import torch

        if not self.networks:
            torch.set_num_threads(1)
        missing = sorted(set(phrases).difference(self.mapping[side]))
        if not missing:
            return
        if self.models is None:
            raise KeyError(f'{stage} missing {len(missing)} frozen {side} transformations')
        print(stage, side, 'missing', len(missing), flush=True)
        start, cpu = time.perf_counter(), time.process_time()
        if side not in self.networks:
            self.networks[side] = Translator(self.models / ('ru-en' if side == 't' else 'en-ru'))
        network = self.networks[side]
        event = dict(stage=stage, side=side, count=0, clipped=0)
        self.events.append(event)
        for _, group in batches(missing, 12):
            lengths = [len(network.tokenizer(s).input_ids) for s in group]
            values = network.translate(group, batch_size=12, max_new_tokens=160)
            updated = {s:normal(t) for s,t in zip(group, values, strict=True)}
            self.mapping[side].update(updated)
            self.extra[side].update(updated)
            event['count'] += len(updated)
            event['clipped'] += sum(n>256 for n in lengths)
            event['seconds'] = round(time.perf_counter()-start, 3)
            event['cpu_seconds'] = round(time.process_time()-cpu, 3)
            self.sync()
            print(stage, side, event['count'], event['seconds'], event['cpu_seconds'], flush=True)

    def complete(self, seeds, depth, stage):
        """Fill only previously unseen edges of the directed graph."""
        visited = set()
        frontier = set(seeds)
        for i in range(1, depth+1):
            if not frontier:
                return
            phase = f'{stage}.{i}'
            self.ensure('u', frontier, phase)
            self.ensure('t', (self.u(y) for y in frontier), phase)
            visited.update(frontier)
            frontier = {self.t(self.u(y)) for y in frontier} - visited

    def prime(self, texts, depth, stage, parse=split):
        """No source article or transformations assumed. Only final strings."""
        english = set()
        russian = set()
        for text in texts:
            if language(text) == 'ru':
                russian.add(text)
            elif language(text) == 'en':
                english.add(normal(text))
        self.ensure('t', (s for text in russian for s in split(text)), stage+'.input')
        for text in russian:
            english.add(' '.join(self.t(s) for s in split(text)))
        if depth:
            self.complete((s for text in english for s in parse(text)), depth, stage)


def configure():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
