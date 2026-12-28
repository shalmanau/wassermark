"""D4d. GFusion sampling with the same word-only Qwen reader as R4."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import resource
import signal
import tempfile
import time

import numpy as np
import requests
import torch
import transformers

from research.gfusion import marked as native
from research.gfusion.core import BLOCK, EOS, MASK, SOURCES, decode, prepare
from research.gfusion.pilot import deadline, device_stats, load_net, save
from wassermark.live_ar import prompt as ar_prompt
from wassermark.prose_generate import ProseWriter, TOKENIZER_SHA, vocabulary
from wassermark.projected_race import compete, distribution, weighted_choice

ARMS = ('plain','presence','8','16')
PROFILES = ('fixed','cool')
KEYS = (3643,3671,3691)
TOP, PENALTY, TEMP, COOL, MIN_RIVAL = 64, 1.07, .75, .45, .10
READER = 'Qwen/Qwen3-0.6B'
REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'
SETUP, TOTAL = 3300, 7800
LIMIT = native.LIMIT


def fetch_qwen(root):
    path = root/'qwen-tokenizer.json'
    uri = f'https://huggingface.co/{READER}/resolve/{REVISION}/tokenizer.json'
    for attempt in range(3):
        try:
            with requests.get(uri,stream=True,timeout=(20,90)) as response:
                response.raise_for_status()
                with path.open('wb') as stream:
                    for part in response.iter_content(chunk_size=2**20):
                        stream.write(part)
            # Pinned SHA-256; no downloaded model or Python code.
            return vocabulary(path)
        except requests.RequestException:
            if attempt==2:
                raise RuntimeError('Qwen tokenizer unavailable') from None


def task():
    text = ar_prompt([{'role':'user','content':'Я'}],False,instruct=True,length='detailed')
    start = '<|im_start|>system\n'
    end = '<|im_end|>\n<|im_start|>user\nЯ<|im_end|>\n<|im_start|>assistant\n'
    if not text.startswith(start) or not text.endswith(end):
        raise ValueError('different R4 chat profile')
    system = text[len(start):-len(end)]
    if not system.startswith('Отвечай ясно и точно по-русски.'):
        raise ValueError('wrong system language')
    return system


def questions():
    raw = native.QUESTION_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != native.SHA:
        raise ValueError('different question file')
    rows = json.loads(raw)['questions']
    if [q['id'] for q in rows] != list(range(6)):
        raise ValueError('wrong question order')
    return [q['prompt'] for q in rows]


def render(root):
    # Keep the author's developer system and insert the R4 system before user.
    # The pinned template places an explicit system turn here. Do not execute it.
    queries = questions()
    tok,regular = prepare(root,queries)
    sep, boundary = '<|role_sep|>\n', '<|message_sep|>\n\n'
    extra = tok.encode('system'+sep+task()+boundary,add_special_tokens=False).ids
    prompts = []
    for row,q in zip(regular,queries,strict=True):
        j = row.index(128001)+1
        p = row[:j]+extra+row[j:]
        suffix = 'system'+sep+task()+boundary+'user'+sep+q+boundary+'assistant'+sep
        if p[j:] != tok.encode(suffix,add_special_tokens=False).ids or p.count(128001)!=3 or MASK in p:
            raise ValueError('GFusion system or user role mismatch')
        if tok.encode(tok.decode(p,skip_special_tokens=False),add_special_tokens=False).ids != p:
            raise ValueError('irreversible GFusion role rendering')
        prompts.append(p)
    return tok,prompts


def jobs():
    for i in range(6):
        rng = np.random.default_rng(55811+i)
        for arm in np.random.default_rng(364270+i).permutation(ARMS).tolist():
            for profile in rng.permutation(PROFILES).tolist():
                yield i,arm,profile


def parameters(i,arm):
    if i not in range(6) or arm not in ARMS:
        raise ValueError('wrong condition')
    width = int(arm) if arm.isdecimal() else 0
    value = int(np.random.default_rng([364271,i]).integers(65536))
    return KEYS[i%3],364272+i,width,value % (1<<width) if width else None


class CrossRace:
    """The generator owns raw IDs. Only the canonical reader supplies events."""
    def __init__(self,tok,reader):
        self.tok = tok
        self.ids = reader.ids
        self.address = reader.address
        self.matches = reader.matches
        self.uniform = reader.uniform

    project = native.NativeRace.project


def competition(codes,prob):
    masses = {}
    for c,p in zip(codes,prob,strict=True):
        if c is not None:
            masses[c] = masses.get(c,0.)+p
    return float(sum(masses.values())-max(masses.values(),default=0.))


class Sampler:
    """A fixed profile and a matched lower-temperature profile, including Plain."""
    def __init__(self,tok,qwen,i,arm,profile):
        if profile not in PROFILES:
            raise ValueError('different profile')
        self.key,self.seed,self.bits,self.payload = parameters(i,arm)
        self.mask,self.vocab,self.arm,self.profile = MASK,native.VOCAB,arm,profile
        self.rng = np.random.default_rng(self.seed)
        reader = ProseWriter(qwen,native.secret(self.key),bits=self.bits,
                             value=self.payload,plain=arm=='plain')
        self.race = CrossRace(tok,reader)
        self.used,self.raced = set(),{}
        self.entropy = self.seconds = self.rivals = 0.
        self.off_prefix = self.decisions = self.cold = self.eligible = 0

    def draw(self,scores,prefix):
        tic = time.perf_counter()
        if len(scores)<self.vocab:
            raise ValueError('different source vocabulary')
        values = scores[:self.vocab].detach().cpu().numpy().astype(float)
        if not np.isfinite(values).all():
            raise ValueError('non-finite scores')
        values[:EOS] = -np.inf
        recent = [t for t in prefix[-64:] if t < self.vocab]
        ids,p = distribution(values,recent,temperature=TEMP,k=TOP,penalty=PENALTY)
        tokens = ids.tolist()
        hidden = self.mask in prefix
        self.decisions += 1
        self.off_prefix += int(hidden)
        rival = 0.
        if not hidden:
            addr,codes = self.race.project(prefix,tokens,self.vocab)
            rival = competition(codes,p)
        self.rivals += rival
        self.eligible += int(rival>=MIN_RIVAL)
        if self.profile == 'cool' and rival < MIN_RIVAL:
            w = p**(TEMP/COOL)
            p = w/w.sum()
            self.cold += 1
        self.entropy -= float(p @ np.log(np.maximum(p,1.e-300)))
        if self.arm == 'plain' or hidden:
            idx = weighted_choice(p,self.rng)
        else:
            idx,winner = compete(p,codes,addr,None,self.race,self.used,self.rng)
            if winner is not None:
                if addr in self.raced:
                    raise RuntimeError('duplicate choice')
                self.raced[addr] = winner
        self.seconds += time.perf_counter()-tic
        return tokens[idx]

    def record(self,i,prompt,result):
        data = native.Sampler.record(self,i,prompt,result)
        if self.cold != (self.decisions-self.eligible if self.profile=='cool' else 0):
            raise ValueError('inconsistent temperature schedule')
        return dict(data,bits=self.bits,profile=self.profile,cooled=self.cold,competitive=self.eligible,
                    rival_mass=self.rivals/max(1,self.decisions))


def run(temp,out):
    start = time.perf_counter()
    torch.set_num_threads(1)
    if transformers.__version__ != '4.57.6' or torch.cuda.device_count()<2:
        raise RuntimeError('Two GPUs and Transformers 4.57.6 are required')
    devices = [torch.device('cuda:0'),torch.device('cuda:1')]
    out.mkdir(exist_ok=True,parents=True)
    stats = dict(torch=torch.__version__,transformers=transformers.__version__,
                 revision=SOURCES['revision'],dtype='float16',block=BLOCK,gamma=.70,
                 temperature=TEMP,top=TOP,limit=LIMIT,penalty=PENALTY,cool=COOL,min_rival=MIN_RIVAL,
                 rows=[],questions=native.SHA,system=task(),initial=device_stats(devices),
                 vocab=READER,reader_sha256=TOKENIZER_SHA,arms=ARMS,profiles=PROFILES)
    save(out/'run.json',stats)
    if min(d['free'] for d in stats['initial'])<12*2**30:
        raise RuntimeError('Insufficient memory. No weights fetched.')
    temp.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=temp) as tempdir:
        folder = Path(tempdir)
        qwen = fetch_qwen(folder)
        net,_,_ = load_net(folder,devices,stats,out)
        tok,prompts = render(folder)
    stats['ready_s'] = time.perf_counter()-start
    signal.alarm(max(1,TOTAL-math.ceil(stats['ready_s'])))
    stats['loaded'] = device_stats(devices)
    widths = [(len(p)+LIMIT+BLOCK-1)//BLOCK*BLOCK for p in prompts]
    if max(widths)>min(net.config.max_position_embeddings,1472):
        raise ValueError('unexpected prompt width')
    stats['widths'] = widths
    save(out/'run.json',stats)
    for i,arm,profile in jobs():
        for d in devices:
            torch.cuda.reset_peak_memory_stats(d)
        writer = Sampler(tok,qwen,i,arm,profile)
        result = decode(net,prompts[i],limit=LIMIT,sampler=writer)
        row = writer.record(i,prompts[i],result)
        row['devices'] = device_stats(devices)
        save(out/f'{i}-{profile}-{arm}.json',row)
        stats['rows'].append({k:v for k,v in row.items() if k not in ('ids','text','events')})
        stats['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        stats['elapsed_s'] = time.perf_counter()-start
        save(out/'run.json',stats)
        print('D4d',len(stats['rows']),'of 48',row['length'],row['calls'],
              round(stats['elapsed_s'],1),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--temp',required=True,type=Path)
    signal.signal(signal.SIGALRM,deadline)
    signal.alarm(SETUP)
    run(**vars(parser.parse_args()))
