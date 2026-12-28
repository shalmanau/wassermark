"""D5. Compare the archived CPU BF16 implementation with Qwen25 in separate processes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import resource
import signal
import time

import numpy as np
from tokenizers import Tokenizer
import torch

from research.qwen.fast_ref import audited
from wassermark.qwen25 import MASK, END, Qwen25, attention, chat_text, verify

QUESTION = 'Give me a short introduction to large language model.'
SYSTEM = 'You are a helpful assistant.'
README = '65dc644309879f40593e77c6dcb5a13c7c45d8c7ed79ee7d8b654308b75c6428'
TEMPLATE = '44d5f08f3f72b837eaad09f13a54c1f9f4eb58d75240334548b7fd52a5437fa5'
DATA = '65af68ca95393e3e99ffbffad60ee746e1cc12f7ec8b3ede5ecda5a812a4e6bc'


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def checked_text(path, checksum):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != checksum:
        raise ValueError(f'Unexpected file {path.name}')
    return content.decode()


def prompts(path, r2, dest):
    from transformers.utils.chat_template_utils import render_jinja_template
    readme = checked_text(path/'README.md', README)
    if QUESTION not in readme or SYSTEM not in readme:
        raise ValueError('Quickstart changed')
    template = checked_text(dest/'chat_template.jinja', TEMPLATE)
    text = chat_text(QUESTION, SYSTEM)
    rendered, _ = render_jinja_template(
        conversations=[[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': QUESTION}]],
        chat_template=template, add_generation_prompt=True)
    if rendered != [text]:
        raise ValueError('Mismatch in official template')
    tok = Tokenizer.from_file(str(path/'tokenizer.json'))
    rows = [json.loads(line) for line in checked_text(r2, DATA).splitlines()]
    long = json.loads((Path(__file__).parents[1]/'length/sources.json').read_text())['long']
    texts = [text] + [chat_text('Question: '+rows[i]['prompt']+'\nReference: '+rows[i]['support'], long)
                      for i in (0, 1, 3)]
    data = [tok.encode(t, add_special_tokens=False).ids for t in texts]
    if list(map(len, data)) != [29, 541, 430, 692]:
        raise ValueError('Unexpected token count')
    return tok, data


def prepare(initial):
    n = len(initial)
    past = n//32*32
    x = torch.tensor([list(initial)+[MASK]*(past+32-n)])
    points = ([past-1] if past else []) + [n-1, n, past+30, past+31]
    cols = torch.tensor(sorted(set(points)))
    partial = x.clone()
    partial[0, n] = 460
    partial[0, past+31] = 398
    if n+2 < past+30:
        partial[0, n+2] = 621
    return past, cols, [x, partial]


def official_logits(model, initial):
    past, pos, values = prepare(initial)
    ref = {}
    if past:
        out = model(values[0][:, :past], use_cache=True, update_past_key_values=True, logits_to_keep=1)
        cache = out.past_key_values
        first = out.logits
    else:
        cache = None
    for i, ids in enumerate(values):
        ref['direct'+str(i)] = model(ids, use_cache=False, logits_to_keep=pos).logits
        if past:
            partial = model(ids[:, past:], use_cache=True, past_key_values=cache,
                            update_past_key_values=False, logits_to_keep=pos[1:]-past)
            if cache.get_seq_length() != past:
                raise RuntimeError('Reference cache changed')
            ref['cache'+str(i)] = torch.cat((first, partial.logits), dim=1)
    return {k:v.float().numpy() for k, v in ref.items()}


def adapter_logits(model, initial):
    past, pos, values = prepare(initial)
    pad = torch.zeros(1, dtype=torch.long)
    result = {}
    if past:
        first, cache = model.block_logits(values[0][:, :past], pad, pos[:1], update=True)
    else:
        cache = None
    for i, ids in enumerate(values):
        full, _ = model.block_logits(ids, pad, pos)
        result['direct'+str(i)] = full
        if past:
            partial, _ = model.block_logits(ids[:, past:], pad, pos[1:]-past, cache=cache)
            if cache.get_seq_length() != past:
                raise RuntimeError('Adapter cache changed')
            result['cache'+str(i)] = torch.cat((first, partial), dim=1)
    return {k:v.float().numpy() for k, v in result.items()}


def compare(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Non-comparable logits')
    error = np.abs(a-b)
    return dict(n=int(a.size), positions=int(a.size//a.shape[-1]),
                max=float(error.max()), mean=float(error.mean(dtype=np.float64)),
                nonzero=int((error > 0).sum()),
                argmax_mismatch=int((a.argmax(-1) != b.argmax(-1)).sum()))


class Budget(Exception):
    pass


def timeout(signum, frame):
    raise Budget()


def check_mask(model):
    total = 0
    delta = 0
    pad = torch.zeros(1, dtype=torch.long)
    for past in (0, 32, 416, 512, 672):
        for width in range(1, 33):
            official = model.model.eval_mask(width, 32, past)
            mask, pos = attention(pad, past, width)
            total += official.numel()
            delta += int((official != mask[0, 0]).sum())
            if not torch.equal(pos[0], torch.arange(past, past+width)):
                raise AssertionError('Incorrect absolute positions')
    return dict(evaluations=160, cells=total, changed=delta)


def quickstart(model, mode, ids, tok, dest):
    visible, eos = None, None
    count, cutoff = 0, False
    def step(*args):
        nonlocal count
        count += 1
    network = model if mode == 'official' else model.model
    hook = network.model.register_forward_pre_hook(step)
    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(360)
    started = time.monotonic()
    try:
        if mode == 'official':
            result = network.generate(torch.tensor([ids]), tokenizer=tok, max_new_tokens=512,
                                      small_block_size=8, threshold=.9)
            seq = result[0, len(ids):].tolist()
            eos = bool(seq and seq[-1] == END)
            visible = seq[:-1] if eos else seq
        else:
            result, calls = model.sample_fast([ids], max_new_tokens=512, subblock=8, threshold=.9)
            if count != calls:
                raise RuntimeError('Unexpected forward count')
            visible = result[0]
            eos = len(visible) < 512
    except Budget:
        cutoff = True
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
        hook.remove()
    time_s = time.monotonic()-started
    out = dict(calls=count, seconds=time_s, cutoff=cutoff)
    if visible is not None:
        text = tok.decode(visible)
        out.update(n=len(visible), stopped=eos, text_sha256=hashlib.sha256(text.encode()).hexdigest())
        (dest/(mode+'-private.json')).write_text(json.dumps(dict(ids=visible, text=text)))
    return out


@torch.inference_mode()
def run(path, r2, dest, mode):
    if torch.get_num_threads() > 2:
        raise RuntimeError('Use at most two CPU threads')
    dest.mkdir(exist_ok=True, parents=True)
    tok, all_prompts = prompts(path, r2, dest)
    if mode == 'official':
        from transformers import __version__
        spec = verify(path)
        cls = audited(path)
        model = cls.from_pretrained(path, local_files_only=True, use_safetensors=True,
                                    dtype=torch.bfloat16, attn_implementation='sdpa').eval()
        mask = check_mask(model)
    else:
        from transformers import __version__
        from wassermark.qwen25 import SOURCES
        spec = SOURCES[path.name]
        model = Qwen25.load(path, dtype=torch.bfloat16)
        mask = None
    meta = dict(mode=mode, revision=spec['revision'], torch=torch.__version__, transformers=__version__,
                dtype='bfloat16', threads=torch.get_num_threads(), mask=mask, checks={})
    print(mode, 'loaded', peak(), flush=True)
    for ids in all_prompts:
        file = dest/(str(len(ids))+'.npz')
        if mode == 'official':
            result = official_logits(model, ids)
            np.savez(file, **result)
        else:
            result = adapter_logits(model, ids)
            with np.load(file, allow_pickle=False) as previous:
                if set(result) != set(previous.files):
                    raise ValueError('Reference directions missing')
                meta['checks'][str(len(ids))] = {k:compare(previous[k], v) for k, v in result.items()}
        del result
        print(mode, 'checked', len(ids), peak(), flush=True)
        (dest/(mode+'.json')).write_text(json.dumps(meta, indent=2)+'\n')
        if peak() > 4_450_000_000:
            raise MemoryError('D5 RSS budget')
    meta['quickstart'] = quickstart(model, mode, all_prompts[0], tok, dest)
    meta['peak_bytes'] = peak()
    (dest/(mode+'.json')).write_text(json.dumps(meta, indent=2)+'\n')
    print(mode, meta['quickstart'], peak(), flush=True)


def report(dest, out):
    src = json.loads((dest/'official.json').read_text())
    actual = json.loads((dest/'adapter.json').read_text())
    for k in ('revision', 'torch', 'transformers', 'threads', 'dtype'):
        if src[k] != actual[k]:
            raise ValueError(f'Different settings: {k}')
    checks = [v for part in actual['checks'].values() for v in part.values()]
    summary = dict(official=src, adapter=actual)
    summary.update({k:sum(item[k] for item in checks) for k in ('n', 'positions', 'nonzero', 'argmax_mismatch')})
    summary['max_abs'] = max(item['max'] for item in checks)
    if not any(r['quickstart']['cutoff'] for r in (src, actual)):
        left, right = [json.loads((dest/(s+'-private.json')).read_text()) for s in ('official', 'adapter')]
        first = next((idx for idx, pair in enumerate(zip(left['ids'], right['ids'])) if pair[0] != pair[1]), None)
        summary.update(tokens_equal=left['ids'] == right['ids'], text_equal=left['text'] == right['text'],
                       first_difference=first)
    out.write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['official', 'adapter', 'report'])
    parser.add_argument('dest', type=Path)
    parser.add_argument('--path', type=Path)
    parser.add_argument('--r2', type=Path)
    parser.add_argument('--out', type=Path)
    a = parser.parse_args()
    if a.mode == 'report':
        report(a.dest, a.out)
    else:
        run(a.path, a.r2, a.dest, a.mode)
