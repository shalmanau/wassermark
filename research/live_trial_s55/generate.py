"""S55, actual marked generations. CPU-only, no prompt or source from the chat."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
import time

import numpy as np
from scipy.special import softmax

from research.trace_s49.audit import tokenizer
from research.trace_s49.cpu import save
from research.trace_s49.steps import PAD, START, END, TOP, TEMP, LIMIT
from wassermark.live_ar import LiveAR, SOURCES
from wassermark.pivot_sampling import Writer
from wassermark.projected_race import compete, weighted_choice
from wassermark.projector import QwenProjector
from wassermark.qwen25 import chat_text
from wassermark.word_track_race import TrackRace
from wassermark.wordcode import words
from .workload import jobs, STAGES, sha

FAST = 'Fast_dLLM_v2_1.5B'


def secret(key):
    return np.random.default_rng([8, key]).bytes(32)


class Trial:
    def __init__(self, tok, job):
        self.arm = job['arm']
        key, seed = secret(job['key']), job['seed']
        self.rng = np.random.default_rng(seed)
        if self.arm == 'pivot':
            self.writer = Writer(tok, key, seed)
        elif self.arm == 'tracks':
            self.reader = TrackRace(tok, key)
            self.project = QwenProjector(self.reader)
            self.used = set()
        elif self.arm == 'clockmark':
            from research.clock_race.controls import AdjacentRace
            self.clock = AdjacentRace(key, self.rng)
        elif self.arm == 'kgw':
            from research.clock_race.controls import KGW
            self.kgw = KGW(job['key'])
        elif self.arm != 'plain':
            raise ValueError('unknown policy')
        self.forward = self.decisions = self.masked = self.no_previous = 0
        self.sampling = self.racing = 0.

    def forward_done(self, device):
        self.forward += 1

    def draw(self, scores, position, prefix):
        if len(prefix) != position:
            raise ValueError('mismatched prefix')
        begin = time.perf_counter()
        self.decisions += 1
        opened = all(v < PAD for v in prefix)
        self.masked += int(not opened)
        prev = prefix[-1] if prefix and prefix[-1] < PAD else None
        self.no_previous += int(bool(prefix) and prev is None)
        if not isinstance(scores, np.ndarray):
            scores = scores.detach().float().cpu().numpy()
        logits = scores[:END+1].astype(float) / TEMP
        logits[START] = -np.inf
        if self.arm == 'kgw' and prev is not None:
            logits[:PAD] += 2. * self.kgw.mask(prev).numpy()
        top = np.argpartition(-logits, TOP-1)[:TOP]
        ids = top[np.lexsort((top, -logits[top]))].tolist()
        p = softmax(logits[ids])
        if not np.all(np.isfinite(p)):
            raise ValueError('bad probability')
        race_start = time.perf_counter()
        if self.arm == 'pivot':
            token = ids[self.writer.draw(prefix if opened else None, ids, p)]
        elif self.arm == 'tracks' and opened:
            addr, codes = self.project(prefix, ids)
            j, _ = compete(p, codes, addr, None, self.reader, self.used, self.rng)
            token = ids[j]
        elif self.arm == 'clockmark':
            token = self.clock.draw(p, ids, prev)
        else:
            token = ids[weighted_choice(p, self.rng)]
        now = time.perf_counter()
        self.sampling += now - begin
        self.racing += now - race_start
        return int(token)


def ar(net, initial, policy, limit):
    llm = net.llm
    llm.reset()
    seq = []
    for i in range(limit):
        llm.eval(initial if not i else seq[-1:])
        policy.forward_done('cpu')
        logits = np.ctypeslib.as_array(llm._ctx.get_logits(), shape=(llm.n_vocab(),))
        t = policy.draw(logits, i, seq)
        if t >= PAD:
            break
        seq.append(t)
    return seq


def load(models, model, meta):
    if model == 'ar4':
        import llama_cpp
        if llama_cpp.__version__ != '0.3.38':
            raise ValueError('wrong llama.cpp')
        meta.update(source=SOURCES[model][2], hashes=[SOURCES[model][3]],
                    llama_cpp=llama_cpp.__version__)
        return LiveAR(models, model=model, threads=1), tokenizer(models, model), ar
    import torch
    import transformers
    from research.paired_prose.run import fast, SUBBLOCK, THRESHOLD
    from wassermark.live_diffusion import _load
    from wassermark.qwen25 import SOURCES as SPECS
    torch.manual_seed(655080)
    torch.set_num_threads(1)
    if transformers.__version__ != '4.57.6' or SUBBLOCK != 8 or THRESHOLD != .90:
        raise ValueError('wrong Fast environment')
    net = _load(models/FAST)
    meta.update(source=FAST, revision=SPECS[FAST]['revision'], torch=torch.__version__,
                transformers=transformers.__version__, threshold=THRESHOLD, subblock=SUBBLOCK)
    return net, net.tokenizer, torch.inference_mode()(fast)


def run(models, out, model, stage):
    folder = out/model/stage
    folder.mkdir(exist_ok=True, parents=True)
    lang = 'ru' if model == 'ar4' else 'en'
    tasks = list(jobs(lang, stage))
    meta = dict(model=model, stage=stage, lang=lang, cpu_threads=1, python=platform.python_version(),
                numpy=np.__version__, workload=sha(), top=TOP, temp=TEMP, limit=LIMIT[model],
                generator=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    ledger = folder/'run.json'
    if ledger.exists():
        saved = json.loads(ledger.read_text())
        if any(saved[k] != v for k, v in meta.items()):
            raise ValueError('different workload, do not mix runs')
    start = time.perf_counter()
    net, tok, generate = load(models, model, meta)
    meta.update(load_s=time.perf_counter()-start)
    save(ledger, meta)
    warm = tasks[0]
    warm_ids = tok.encode(chat_text(warm['prompt'], warm['system']), add_special_tokens=False).ids
    begin = time.perf_counter()
    generate(net, warm_ids, Trial(tok, dict(warm, arm='plain', seed=755080)), 8)
    meta.update(warm_s=time.perf_counter()-begin)
    print(model, 'ready', round(meta['load_s'], 2), round(meta['warm_s'], 2), flush=True)
    for i, job in enumerate(tasks, 1):
        filename = folder/f"{job['id']:02d}-{job['arm']}.json"
        if filename.exists():
            stored = json.loads(filename.read_text())
            if not all(stored[k] == v for k,v in job.items() if k not in ('prompt','system')):
                raise ValueError('incompatible partial results')
            continue
        prompt = chat_text(job['prompt'], job['system'])
        initial = tok.encode(prompt, add_special_tokens=False).ids
        if model=='ar4' and initial != net.llm.tokenize(prompt.encode(), special=True):
            raise ValueError('GGUF prompt differs')
        begin = time.perf_counter()
        policy = Trial(tok, job)
        startup = time.perf_counter()-begin
        start = time.perf_counter()
        ids = list(map(int, generate(net, initial, policy, LIMIT[model])))
        elapsed = time.perf_counter()-start
        text = tok.decode(ids, skip_special_tokens=False).strip()
        if model=='ar4' and text != net.llm.detokenize(ids).decode('utf-8','replace').strip():
            raise ValueError('GGUF output differs')
        if not ids or any(t >= PAD or t < 0 for t in ids) or '\ufffd' in text.rstrip('\ufffd'):
            raise ValueError('invalid visible answer')
        rec = {k:v for k,v in job.items() if k not in ('prompt','system')}
        rec.update(model=model, prompt_tokens=len(initial), tokens=len(ids), text=text.rstrip('\ufffd'),
                   partial=text.endswith('\ufffd'), capped=len(ids)==LIMIT[model], ids=ids,
                   startup_s=startup, seconds=elapsed, sampler_s=policy.sampling, race_s=policy.racing,
                   decisions=policy.decisions, forwards=policy.forward, masked=policy.masked,
                   no_previous=policy.no_previous, max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        save(filename, rec)
        print(i, job['id'], job['arm'], len(ids), len(words(text)), round(elapsed, 2), flush=True)
        meta.update(n=i)
        save(ledger, meta)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('models', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('model', choices=('ar4', 'fast'))
    cli.add_argument('stage', choices=STAGES)
    args = cli.parse_args()
    run(args.models, args.out, args.model, args.stage)
