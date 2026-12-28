"""B5d. Use the actual DMark CUDA rows, logits API and detector on the B5 Fast path."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import time

import numpy as np
from scipy.stats import binom, norm
import torch
import transformers

from research.dmark_fast import upstream
from research.dmark_fast.table import Packed
from research.paired_prose import run as base
from research.paired_prose.evaluate import quality, variants
from research.qwen.q2 import fetch
from wassermark.qwen25 import END, PAD, START, Qwen25
from wassermark.wordcode import MIN_WORDS, lexical_text, words

ARMS = ('plain', 'native', 'logit')
MODEL = 'Fast_dLLM_v2_1.5B'
VOCAB = 151936
DELTA = 2.
LEGACY_END = {126081, 126348}


class Sampler:
    """Track only tokens visible before *this* model call, as in the source."""
    def __init__(self, module, mark, arm, last_prompt):
        if arm not in ARMS[1:]:
            raise ValueError('Not a DMark arm')
        self.module, self.mark, self.arm = module, mark, arm
        self.history = {-1: last_prompt}
        self.pending = {}
        self.forwards = self.decisions = self.no_context = 0
        self.left = self.right = self.both = self.same_step_left = 0
        self.changed = 0
        self.seconds = self.base_entropy = 0.

    def forward_done(self, device):
        self.history.update(self.pending)
        self.pending.clear()
        self.forwards += 1
        base.sync(device)

    def draw(self, scores, position, prefix):
        start = time.perf_counter()
        if position in self.history or position in self.pending or len(prefix) != position:
            raise ValueError('Repeated decision or invalid positional offset')
        prev = self.history.get(position-1)
        nxt = self.history.get(position+1)
        if position and prev is not None and prefix[-1] != prev:
            raise ValueError('Frozen context differs from generator')
        self.same_step_left += int(position-1 in self.pending)
        self.left += int(prev is not None)
        self.right += int(nxt is not None)
        self.both += int(prev is not None and nxt is not None)
        self.no_context += int(prev is None and nxt is None)
        self.decisions += 1

        # A common support with B5's ordinary sampling and the newer controls.
        raw = scores[:END+1].float().clone()
        raw[START] = -torch.inf
        _, ids = (raw/base.TEMP).topk(base.TOP)
        original = raw[ids]
        y = self.module.noise(original, base.TEMP)
        if not (torch.isfinite(y) & (y > 0.)).all():
            raise ValueError('Non-finite or zero DMark score')
        candidates = y if self.arm == 'native' else y.log()/base.TEMP
        full = candidates.new_full(scores.shape, -torch.inf)
        full[ids] = candidates
        # The token used by Fast is the upstream decision, not the oracle below.
        token = int(self.mark.apply_once(full, None, prev, None, nxt))
        independent = candidates.clone()
        delta = self.mark.watermark_config.delta
        if prev is not None:
            independent += self.mark.bitmap.at(prev, ids).double()*delta
        if nxt is not None:
            independent += self.mark.bitmap.at(ids, nxt).double()*delta
        if token != int(ids[independent.argmax()]):
            raise ValueError('DMark support or directed-pair replay mismatch')
        self.changed += int(token != int(ids[candidates.argmax()]))
        logp = (original/base.TEMP).double().log_softmax(-1)
        self.base_entropy += float(-torch.dot(logp.exp(), logp))
        self.pending[position] = token
        self.seconds += time.perf_counter()-start
        return token


def generate(net, row, arm, module, mark, seed, limit=base.LIMIT):
    torch.manual_seed(seed)
    if arm == 'plain':
        return base.generate(net, row, 'plain', seed, None, base.KEY, limit)
    initial = base.prompt(net.tokenizer, row)
    sampler = Sampler(module, mark, arm, initial[-1])
    base.sync(net.device)
    start = time.perf_counter()
    ids = base.fast(net, initial, sampler, limit)
    base.sync(net.device)
    seconds = time.perf_counter()-start
    text = net.tokenizer.decode(ids).strip()
    if '\ufffd' in text and len(ids) < limit:
        raise ValueError('Encoding error')
    display = text.rstrip('\ufffd')
    return dict(model=net.family, source=row['source'], arm=arm, key=base.KEY, seed=seed,
                seconds=seconds, sampler=sampler.seconds, forwards=sampler.forwards,
                decisions=sampler.decisions, changed=sampler.changed, left=sampler.left,
                right=sampler.right, both=sampler.both, no_context=sampler.no_context,
                same_step_left=sampler.same_step_left,
                base_entropy=sampler.base_entropy/max(1, sampler.decisions),
                prompt_tokens=len(initial), tokens=len(ids), capped=len(ids)==limit,
                incomplete_utf8=display!=text, ids=ids, text=display)


def score(ids, refuse, detector, table):
    """Call upstream Detector.detect, then independently check every count."""
    _, z = detector.detect(torch.tensor(ids, dtype=torch.long), prompt_len=1)
    limit = next((i for i in range(1, len(ids)) if ids[i] in LEGACY_END), len(ids))
    a = torch.tensor(ids[:limit], device=table.device, dtype=torch.long)
    green = table.at(a[:-1], a[1:]).tolist()
    count = len(green)
    expected = 2.*(sum(green)-.5*count)/np.sqrt(count) if count else 0.
    if abs(z-expected) > 1e-8:
        raise ValueError('Official DMark detector and bitmap disagree')
    unique = {(ids[i], ids[i+1]): value for i, value in enumerate(green) if ids[i] != 0}
    p_unique = float(binom.sf(sum(unique.values())-1, len(unique), .5)) if unique else 1.
    return dict(z=z, hits=sum(green), n=count, unique_hits=sum(unique.values()), unique_n=len(unique),
                stopped=limit<len(ids), p=1. if refuse or not count else float(norm.sf(z)),
                unique_p=1. if refuse else p_unique)


def evaluate(net, row, generated, detector, table):
    reader = base.reader(net.tokenizer, 'absolute', base.KEY)
    text = generated['text']
    q = quality(text, row)
    q['complete'] = q['complete'] and not generated['incomplete_utf8'] and '\ufffd' not in text
    if reader.ids(text) != reader.ids(lexical_text(text).upper().replace(' ', '   ')):
        raise ValueError('Lexical retyping mismatch')
    start = time.perf_counter()
    results = {}
    for name, view in variants(text, reader):
        results[name] = score(reader.ids(view), len(words(view)) < MIN_WORDS, detector, table)
    if results['clean'] != results['typed'] or len(results) != 22:
        raise ValueError('Inconsistent variants or scores after retyping')
    short = len(words(text)) < MIN_WORDS
    encoded = net.tokenizer.encode(text, add_special_tokens=False).ids
    actual = generated['ids']
    last_prompt = base.prompt(net.tokenizer, row)[-1]
    results['actual_ids'] = score(actual, short, detector, table)
    results['text'] = score(encoded, short, detector, table)
    results['with_prompt'] = score([last_prompt]+actual, short, detector, table)
    return dict(quality=q, scores=results, retokenized=actual!=encoded,
                evaluation_seconds=time.perf_counter()-start)


def run(data, models, out):
    if (hashlib.sha256(data.read_bytes()).hexdigest() != base.FROZEN
            or (base.TEMP, base.TOP, base.THRESHOLD, base.SUBBLOCK, base.LIMIT, base.KEY)
            != (.85, 64, .90, 8, 192, 3011)):
        raise ValueError('Mismatch with the declared B5 inputs')
    rows = [json.loads(line) for line in data.read_text().splitlines()]
    if len(rows) != 12 or len({r['source'] for r in rows}) != 12:
        raise ValueError('Wrong sample count')
    if not torch.cuda.is_available():
        raise RuntimeError('The upstream DMark RNG requires CUDA')
    out.mkdir(exist_ok=True, parents=True)
    metadata = dict(data=base.FROZEN, python=platform.python_version(), torch=torch.__version__,
                    transformers=transformers.__version__, numpy=np.__version__, temp=base.TEMP,
                    limit=base.LIMIT, top=base.TOP, threshold=base.THRESHOLD, subblock=base.SUBBLOCK,
                    system=base.SYSTEM, gpu=torch.cuda.get_device_name(), key=base.KEY,
                    ratio=.5, delta=DELTA, vocab=VOCAB, strategy='bidirectional',
                    upstream=upstream.REPOSITORY, revision=upstream.REVISION, sha256=upstream.FILES)
    with TemporaryDirectory() as source:
        module = upstream.load(source, download=True)
    print('Checked direct DMark sources', upstream.REVISION, flush=True)
    cfg = module.Config(vocab_size=VOCAB, ratio=.5, delta=DELTA, key=base.KEY,
                        prebias=False, strategy='bidirectional')
    start = time.perf_counter()
    net = Qwen25.load(fetch(models, MODEL), device='cuda')
    base.sync(net.device)
    if net.family != 'fast' or net.model.config.vocab_size != VOCAB:
        raise ValueError('Wrong model')
    metadata['download_and_load_s'] = time.perf_counter()-start
    start = time.perf_counter()
    table = Packed.build(cfg)
    base.sync(net.device)
    metadata.update(pack_seconds=time.perf_counter()-start, table_bytes=table.bits.numel(),
                    setup_peak_bytes=torch.cuda.max_memory_allocated())
    print('Checked packed table', metadata['table_bytes'], metadata['pack_seconds'], flush=True)
    mark = module.Watermark(cfg, table)
    detector = module.Detector(cfg)
    for arm in ARMS:
        trial = generate(net, base.WARMUP, arm, module, mark, 40001, limit=8)
        warm = dict(trial, **evaluate(net, base.WARMUP | {'answer': 'heat'}, trial, detector, table))
        json.dumps(warm, ensure_ascii=False, allow_nan=False)
    torch.cuda.reset_peak_memory_stats()
    count = 0
    with (out/'fast.jsonl').open('x') as stream:
        for i, row in enumerate(rows):
            for arm in np.random.default_rng(9071+i).permutation(ARMS).tolist():
                generated = generate(net, row, arm, module, mark, 58000+i)
                record = dict(generated, **evaluate(net, row, generated, detector, table))
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
                stream.flush()
                count += 1
            metadata.update(n=count, peak_bytes=torch.cuda.max_memory_allocated(),
                            peak_reserved=torch.cuda.max_memory_reserved())
            (out/'run.json').write_text(json.dumps(metadata, indent=2)+'\n')
            print(i+1, 'of', len(rows), count, 'answers', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'models', 'out'):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
