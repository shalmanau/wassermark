"""One fixed D4b trial. No private prompts or key material are required."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import resource
import signal
import tempfile
import time

import numpy as np
from scipy.special import softmax
import torch
import transformers

from research.gfusion.core import BLOCK, EOS, MASK, SOURCES, decode, prepare
from research.gfusion.pilot import deadline, device_stats, load_net, save
from wassermark.local_race import LocalRace
from wassermark.projected_race import compete, weighted_choice
from wassermark.walsh_local import LocalClasses, WalshLocal, cell
from wassermark.wordcode import lexical_text

QUESTION_PATH = Path(__file__).with_name('questions.json')
SHA = 'f18cd0aed9299fab10e9b61ac6529b78f2b049ec4cd2ea8f06ebf55dc6b3f1f0'
ARMS = ('plain', 'local', 'local8')
KEYS = (3211, 3253, 3299)
LIMIT, VOCAB = 288, 128000
TEMP, TOP = .75, 64


def questions():
    if hashlib.sha256(QUESTION_PATH.read_bytes()).hexdigest() != SHA:
        raise ValueError('Different question set')
    data = json.loads(QUESTION_PATH.read_text())
    rows = data['questions']
    if [q['id'] for q in rows] != list(range(6)):
        raise ValueError('Different question order')
    return [q['prompt']+'\n'+data['instruction'] for q in rows]


def message(i):
    return int(np.random.default_rng([54117, i]).integers(256))


def secret(k):
    return np.random.default_rng([8, k]).bytes(32)


class NativeRace(LocalRace):
    def __init__(self, tokenizer, key, payload):
        super().__init__(tokenizer, key)
        self.writer = (WalshLocal(LocalClasses(tokenizer), key, bits=8, message=payload)
                       if payload is not None else None)

    def uniform(self, address, token_id):
        if self.writer is not None:
            return self.writer.uniform(cell(address, token_id), 0)
        return super().uniform(address, token_id)

    def project(self, prefix, candidates, vocab=VOCAB):
        """Project the entire observed prefix, including any incomplete UTF-8 bytes."""
        original = self.tok.decode(prefix, skip_special_tokens=False)
        base = self.ids(original)
        n = len(base)
        codes = []
        for v in candidates:
            if not EOS < v < vocab:
                codes.append(None)
                continue
            text = self.tok.decode(prefix+[v], skip_special_tokens=False)
            if text.endswith('\ufffd'):
                codes.append(None)
                continue
            ids = self.ids(text)
            codes.append(ids[n] if len(ids) > n and ids[:n] == base else None)
        return self.address(base), codes


class Sampler:
    """One trajectory. A hidden left slot can never seed a local address."""
    def __init__(self, tok, i, arm, *, vocab=VOCAB, mask=MASK):
        if arm not in ARMS or not 0 <= i < 6:
            raise ValueError('Undeclared treatment')
        self.arm, self.mask, self.vocab = arm, mask, vocab
        self.payload = message(i) if arm == 'local8' else None
        self.key = KEYS[i % 3]
        self.race = NativeRace(tok, secret(self.key), self.payload)
        self.seed = 82300 + i
        self.rng = np.random.default_rng(self.seed)
        self.used, self.raced = set(), {}
        self.entropy = self.seconds = 0.
        self.off_prefix = self.decisions = 0

    def draw(self, scores, prefix):
        started = time.perf_counter()
        if not EOS < self.vocab <= len(scores):
            raise ValueError('Vocab size mismatch')
        values = scores[EOS:self.vocab].float()
        logits, ids = values.topk(min(TOP, len(values)))
        values = logits.cpu().numpy().astype(float)
        tokens = (ids+EOS).tolist()
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite decisions')
        prob = softmax(values/TEMP)
        self.entropy -= float(prob @ np.log(np.maximum(prob, 1.e-300)))
        self.decisions += 1
        unavailable = self.mask in prefix
        self.off_prefix += int(unavailable)
        if self.arm == 'plain' or unavailable:
            idx = weighted_choice(prob, self.rng)
        else:
            addr, codes = self.race.project(prefix, tokens, self.vocab)
            idx, winner = compete(prob, codes, addr, None, self.race, self.used, self.rng)
            if winner is not None:
                if addr in self.raced:
                    raise RuntimeError('Duplicate event')
                self.raced[addr] = winner
        self.seconds += time.perf_counter()-started
        return tokens[idx]

    def record(self, i, prompt, result):
        ids = result['ids']
        events = result['events']
        n = len(ids)
        if (len(events) != self.decisions or n > LIMIT or
                any(not EOS < t < self.vocab for t in ids) or
                not result['eos'] and n != LIMIT):
            raise ValueError('Invalid visible trajectory')
        order, counts = {}, {}
        ready = 0
        all_missing = 0
        for e in events:
            j = e['position']
            if j < 0 or j in order or e['token'] == self.mask:
                raise ValueError('Invalid reveal or duplicate event')
            known = all(k in order for k in range(j))
            all_missing += int(not known)
            if j < n:
                ready += int(known)
                counts[e['step']] = counts.get(e['step'], 0)+1
            order[j] = e['token']
        if (all_missing != self.off_prefix or [order[j] for j in range(n)] != ids
                or result['eos'] and order[n] != EOS
                or set(e['step'] for e in events) != set(range(1, result['calls']+1))):
            raise ValueError('Reveal or stopping mismatch')
        raw = self.race.tok.decode(ids, skip_special_tokens=True)
        text = raw.rstrip('\ufffd')
        if '\ufffd' in text:
            raise ValueError('Internal encoding failure')
        observed = self.race.ids(text)
        if observed != self.race.ids(lexical_text(text).upper().replace(' ', '   ')):
            raise ValueError('Retyping mismatch')
        return dict(**result, index=i, arm=self.arm, key=self.key, seed=self.seed,
                    payload=self.payload, prompt_length=len(prompt), text=text,
                    length=n, incomplete_utf8=raw != text, off_prefix=self.off_prefix,
                    sampled_s=self.seconds, entropy=self.entropy/max(self.decisions, 1),
                    ready=ready, ready_before=sum(e['ready'] for e in events if e['position'] < n),
                    simultaneous=sum(k for k in counts.values() if k > 1),
                    computed=len(events), units=len(observed), raced=len(self.raced),
                    aligned=self.race.matches(observed, self.raced))


def run(temp, out):
    started = time.perf_counter()
    torch.set_num_threads(1)
    if transformers.__version__ != '4.57.6' or torch.cuda.device_count() < 2:
        raise RuntimeError('Requires two GPUs and Transformers 4.57.6')
    queries = questions()
    devices = [torch.device('cuda:0'), torch.device('cuda:1')]
    out.mkdir(exist_ok=True, parents=True)
    stats = dict(torch=torch.__version__, transformers=transformers.__version__,
                 revision=SOURCES['revision'], dtype='float16', block=BLOCK, gamma=.70,
                 temperature=TEMP, top=TOP, limit=LIMIT, rows=[], questions=SHA,
                 initial=device_stats(devices), vocab='GFusion', arms=ARMS)
    save(out/'run.json', stats)
    if min(d['free'] for d in stats['initial']) < 12*2**30:
        raise RuntimeError('Insufficient memory. No weights fetched.')
    temp.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=temp) as folder:
        net, _, _ = load_net(Path(folder), devices, stats, out)
        tok, prompts = prepare(Path(folder), queries)
    stats['ready_s'] = time.perf_counter()-started
    stats['loaded'] = device_stats(devices)
    widths = [(len(p)+LIMIT+BLOCK-1)//BLOCK*BLOCK for p in prompts]
    if max(widths) > min(net.config.max_position_embeddings, 1376):
        raise ValueError('Unexpected context length')
    stats['widths'] = widths
    save(out/'run.json', stats)
    for i, prompt in enumerate(prompts):
        for arm in np.random.default_rng([54119, i]).permutation(ARMS).tolist():
            for d in devices:
                torch.cuda.reset_peak_memory_stats(d)
            writer = Sampler(tok, i, arm)
            result = decode(net, prompt, limit=LIMIT, sampler=writer)
            row = writer.record(i, prompt, result)
            row['devices'] = device_stats(devices)
            save(out/f'{i}-{arm}.json', row)
            stats['rows'].append({k:v for k, v in row.items() if k not in ('ids', 'text', 'events')})
            stats['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            stats['elapsed_s'] = time.perf_counter()-started
            save(out/'run.json', stats)
            print('D4b', len(stats['rows']), 'of 18', row['length'], row['calls'],
                  round(row['seconds'], 1), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--temp', required=True, type=Path)
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(75*60)
    run(**vars(parser.parse_args()))
