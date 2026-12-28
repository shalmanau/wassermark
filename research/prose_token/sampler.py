"""Check the real llama.cpp sampler chain on known logits without GGUF weights."""
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
from types import SimpleNamespace

import llama_cpp as ll
import numpy as np
from scipy.special import softmax

from wassermark.prose_token import ProseToken, VOCAB


def run(mark, temp, strength):
    size = 151936
    payload = (ll.llama_token_data*size)()
    data = np.ctypeslib.as_array(payload)
    data['id'] = np.arange(size)
    original = np.full(size, -20., dtype=np.float32)
    ordinary = np.flatnonzero(mark._weights)[:48]
    original[ordinary] = np.linspace(3., -.3, 48, dtype=np.float32)
    end = VOCAB + 2
    original[end] = 3.25
    data['logit'] = original
    tokens = ll.llama_token_data_array(payload, size, -1, False)
    last = int(ordinary[0])
    stub = SimpleNamespace(_n_vocab=size, last_n_tokens_size=64,
                           _input_ids=np.array([last], dtype=np.int32), _seed=42)
    callback = mark.llama_processor(temp, strength)
    received = []
    def record(ids, logits):
        received.append(np.array_equal(logits, original))
        return callback(ids, logits)
    chain = ll.Llama._init_sampler(stub, top_k=32, top_p=.9, min_p=.05, temp=temp,
                                  repeat_penalty=1.07, logits_processor=[record])
    try:
        ll.llama_sampler_accept(chain.sampler, last)
        ll.llama_sampler_apply(chain.sampler, ctypes.byref(tokens))
        kept = np.array([tokens.data[i].id for i in range(tokens.size)])
        logits = np.array([tokens.data[i].logit for i in range(tokens.size)])
        probs = np.array([tokens.data[i].p for i in range(tokens.size)])
    finally:
        chain.close()
    expected = original.copy().astype(np.float64)
    expected[:VOCAB] += mark.shift_numpy(temp, strength)
    expected[last] /= 1.07
    idx = np.argsort(-expected, kind="stable")[:32]
    until = int(np.searchsorted(np.cumsum(softmax(expected[idx])), .9)) + 1
    idx = idx[:until]
    idx = idx[expected[idx] >= expected[idx[0]] + np.log(.05)]
    target = expected[idx]/temp
    if (received != [True] or not np.array_equal(idx, kept)
            or end not in kept or last not in kept
            or not np.allclose(target, logits, rtol=0., atol=5e-6)
            or not np.allclose(softmax(target), probs, rtol=0., atol=5e-6)):
        raise AssertionError((received, kept, idx, logits, target, probs, softmax(target)))
    return dict(method=mark.method, temp=temp, strength=strength, input_size=size,
                callback_calls=len(received), unchanged_input=received[0], kept=len(kept),
                repeated_retained=bool(last in kept), special_retained=bool(end in kept),
                max_logit_error=float(np.max(abs(target-logits))),
                max_probability_error=float(np.max(abs(softmax(target)-probs))))


def main(args):
    ll.llama_backend_init()
    rows = []
    for method in ('unigram', 'h2'):
        mark = ProseToken(args.tokenizer, method=method, seed=17, table_path=args.table)
        rows.extend(run(mark, temp, strength) for temp, strength in ((.5, .85), (.65, 1.35)))
    report = dict(package='llama-cpp-python', version=ll.__version__, rows=rows)
    args.out.write_text(json.dumps(report, indent=2)+'\n')
    print(report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('tokenizer', 'table', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    main(p.parse_args())
