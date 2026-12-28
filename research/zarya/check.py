"""D3 technical gate on pinned tokenizer, stock Qwen3 and Zarya weights."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import resource
import time

from tokenizers import Tokenizer
import torch
import transformers

from wassermark.qwen3 import SOURCES as BASE
from wassermark.zarya import (MASK, MODES, PAD, SOURCES, Zarya, _digest,
                              chat_text, schedule)

QUESTIONS = json.loads((Path(__file__).parents[1]/'prose_race'/'prompts.json').read_text())


def lexical(folder, baseline):
    if _digest(baseline) != BASE['ar'][3]:
        raise ValueError('Wrong Qwen3 tokenizer')
    a, b = [json.loads(p.read_bytes()) for p in (baseline, folder/'tokenizer.json')]
    ma, mb = (t['model'] for t in (a, b))
    if len(ma['vocab']) != PAD or ma['vocab'] != mb['vocab'] or ma['merges'] != mb['merges']:
        raise ValueError('BPE tables do not match')
    ta, tb = [Tokenizer.from_file(str(p)) for p in (baseline, folder/'tokenizer.json')]
    if tb.token_to_id('<|mdm_mask|>') != MASK:
        raise ValueError('Incorrect special token')
    samples = QUESTIONS + [chat_text([dict(role='user', content=q)]) for q in QUESTIONS]
    matches = sum(ta.encode(q).ids == tb.encode(q).ids for q in samples)
    if matches != len(samples):
        raise ValueError('Different visible tokenization')
    return dict(vocab=len(ma['vocab']), merges=len(ma['merges']), examples=matches,
                same_pre_tokenizer=a['pre_tokenizer']==b['pre_tokenizer'],
                same_normalizer=a['normalizer']==b['normalizer'])


@torch.inference_mode()
def check_cache(net, mode):
    """Check all logits against uncached full-backbone forwards, before any top-k."""
    msg = [dict(role='user', content='Лёд?')]
    prompt = net.tokenizer.encode(chat_text(msg), add_special_tokens=False).ids
    cfg = dict(mode=mode, max_new_tokens=8, steps=3, seed=715)
    decisions = []
    def select(logits, pos, prefix):
        decisions.append((pos, logits.float().clone()))
        return int(logits[:PAD].argmax())
    cached = net.generate(msg, pick=select, **cfg)
    n = len(prompt)
    order, widths = schedule(mode, n, 8, 3, 715)
    seq = torch.tensor([prompt + [MASK]*8], device=net.device)
    perm = torch.tensor([order], device=net.device)
    length = n
    maximum = 0.
    for width in widths:
        end = length if mode == 'ar' else length + width
        pos = perm[:, :end]
        x = seq.gather(1, pos)
        # Match the full, uncached backbone call in generate_samples, without
        # logits_to_keep and with position IDs in original rather than causal order.
        full = net.model(input_ids=x, position_ids=pos, attention_mask=torch.ones_like(x),
                         use_cache=False).logits[0, -width:].float()
        for j, scores in enumerate(full):
            place = int(perm[0, length+j])
            observed, row = decisions[length-n+j]
            if observed != place-n or int(scores.argmax()) != int(row.argmax()):
                raise ValueError('Argmax mismatch or wrong position')
            delta = float((scores-row).abs().max())
            if not delta <= .001:
                raise ValueError(f'Uncached logit error {delta}')
            maximum = max(maximum, delta)
            seq[0, place] = row[:PAD].argmax()
        length += width
    if seq[0, n:].tolist() != cached['ids']:
        raise ValueError('Resequencing mismatch')
    return dict(tokens=8, forwards=len(widths), max_error=maximum, order=order[n:])


def run(folder, baseline, out, *, natural=False):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    stats = dict(name=folder.name, revision=SOURCES[folder.name]['revision'], torch=torch.__version__,
                 transformers=transformers.__version__, python=platform.python_version(),
                 device='cpu', dtype='float32', threads=1,
                 shuffle_prompt=not natural, no_thinking=not natural,
                 tokenizer=lexical(folder, baseline), checks={}, rows=[])
    print(stats, flush=True)
    start = time.perf_counter()
    net = Zarya.load(folder)
    stats.update(load_s=time.perf_counter()-start, parameters=sum(p.numel() for p in net.model.parameters()))
    print('loaded', stats['load_s'], stats['parameters'], flush=True)
    if not natural:
        for mode in MODES:
            stats['checks'][mode] = check_cache(net, mode)
            print(mode, stats['checks'][mode], flush=True)
        (out/'checks.json').write_text(json.dumps(stats, indent=2)+'\n')
    for i, question in enumerate(QUESTIONS[:2]):
        for mode in (('mdm', 'ar', 'sequential') if natural else MODES):
            seed = 63001+i
            result = net.generate([dict(role='user', content=question)], mode=mode,
                                  max_new_tokens=64, temperature=.7, top_k=64, steps=16, seed=seed,
                                  shuffle_prompt=not natural, no_thinking=not natural)
            (out/f'{i}-{mode}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
            count = len(result['ids'])
            trigram = Counter(zip(result['ids'], result['ids'][1:], result['ids'][2:]))
            row = dict(index=i, mode=mode, seed=seed, text=result['text'], eos=result['eos'],
                       length=count, computed=len(result['events']), calls=result['calls'],
                       seconds=result['seconds'], repeat3=sum(v-1 for v in trigram.values()),
                       ready=sum(e['position']<count and e['ready'] for e in result['events']))
            print(row, flush=True)
            stats['rows'].append(row)
            stats['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            (out/'results.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--natural', action='store_true', help='D3a after MDM failure')
    args = p.parse_args()
    run(args.models/'Zarya-0.6B', args.models/'Qwen3-0.6B'/'tokenizer.json', args.out,
        natural=args.natural)
