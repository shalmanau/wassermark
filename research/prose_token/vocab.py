"""Audit ordinary Qwen vocabulary entries and BPE IDs, loading no GGUF weights."""
import argparse
from contextlib import closing
import importlib.metadata
import itertools
import json
from pathlib import Path

import llama_cpp
from llama_cpp._internals import LlamaModel
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from research.prose_token.fit import DATA, TOKENIZER, VOCAB, digest
from wassermark.live_ar import SOURCES

HAND = ["Русский текст!", " русский текст", "Ещё ы ё Й 2026.", "leading space",
        " leading space", "  double space ", "I’m testing\tnewlines.\n",
        "Вода, water и H₂O", "«Русское» тире — ok.", "what's up?", "Δσ = 1.0", "🙂🙃"]


def audit(args):
    if digest(args.data) != DATA:
        raise ValueError("OPUS version mismatch")
    rows = (r["translation"] for batch in pq.ParquetFile(args.data).iter_batches(2048, use_threads=False)
            for r in batch.to_pylist())
    cases = [v[k] for v in itertools.islice(rows, 120_000, 120_512) for k in ("en", "ru")]+HAND
    target = args.models/"Qwen3-0.6B"/"tokenizer.json"
    if digest(target) != TOKENIZER:
        raise ValueError("Expected Qwen3 tokenizer")
    base = Tokenizer.from_file(str(target))
    names = [base.id_to_token(i) for i in range(VOCAB)]
    ids = [base.encode(t, add_special_tokens=False).ids for t in cases]
    result = dict(entries=VOCAB, n_cases=len(cases), n_ids=sum(map(len, ids)), models={},
                  llama_cpp=importlib.metadata.version("llama-cpp-python"))
    def test(name, size, get, encode):
        mismatch = sum(get(i) != value for i, value in enumerate(names))
        unequal = [i for i, text in enumerate(cases) if encode(text) != ids[i]]
        result["models"][name] = dict(vocab=size, mismatched_tokens=mismatch,
                                      mismatched_strings=len(unequal), indices=unequal[:16])
    fast = Tokenizer.from_file(str(args.models/"Fast_dLLM_v2_1.5B/tokenizer.json"))
    test("fast", fast.get_vocab_size(), fast.id_to_token,
         lambda t: fast.encode(t, add_special_tokens=False).ids)
    llama_cpp.llama_backend_init()
    for name in ("ar", "ar4"):
        path = args.models/SOURCES[name][2]
        if digest(path) != SOURCES[name][3]:
            raise ValueError("Wrong pinned GGUF")
        params = llama_cpp.llama_model_default_params()
        params.vocab_only, params.n_gpu_layers = True, 0
        with closing(LlamaModel(path_model=str(path), params=params, verbose=False)) as m:
            test(name, m.n_vocab(), m.token_get_text,
                 lambda t: m.tokenize(t.encode(), add_bos=False, special=False))
    result["passed"] = all(not (d["mismatched_tokens"] or d["mismatched_strings"])
                            for d in result["models"].values())
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "data", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    res = audit(args)
    print(res)
    args.out.write_text(json.dumps(res, indent=2)+"\n")
