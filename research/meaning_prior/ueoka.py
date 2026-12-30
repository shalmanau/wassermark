"""M87-U wrapper. The pinned upstream MIT implementation is read from a separate checkout."""
import argparse
from contextlib import redirect_stdout
from functools import lru_cache
import hashlib
from importlib.metadata import version
import importlib.util
import io
import json
from pathlib import Path
import time

from wassermark.encoders import Translator
from .prepare import load_corpus

SOURCE_SHA = '6ceebe8a244e4ff65ce65267351522c037fdb62a2d7a588791fe975f22583225'
STOP_SHA = 'f6d005956f407dbc6ea32e5ff0c7e8e6f71488d3239b9023efdc7fc139d6375b'
PARAMS = dict(mask_interval=3, score_threshold=0.01)


def upstream(root):
    import nltk

    script = root / 'masked_stego' / 'masked_stego.py'
    nltk.data.path[:] = [str(root / 'nltk_data')]
    stops = root / 'nltk_data' / 'corpora' / 'stopwords' / 'english'
    if (hashlib.sha256(script.read_bytes()).hexdigest() != SOURCE_SHA
            or hashlib.sha256(stops.read_bytes()).hexdigest() != STOP_SHA):
        raise ValueError('Different source or English stopword revision')
    spec = importlib.util.spec_from_file_location('ueoka_upstream', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MaskedStego


def reader(model):
    @lru_cache(maxsize=None)
    def decode(text):
        try:
            bits = model.decode(text, **PARAMS)['decoded_message']
        except (ValueError, IndexError, RuntimeError) as error:
            return type(error).__name__
        return bits[:4] if len(bits) >= 4 else 'short'
    return decode


def main():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('corpus', 'checkout', 'bert', 'opus', 'report'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    start, cpu = time.perf_counter(), time.process_time()
    docs = [d for d in load_corpus(args.corpus) if d['lang'] == 'ru' and not d['train']]
    cls = upstream(args.checkout)
    sender = cls(str(args.bert))
    decode = reader(cls(str(args.bert)))
    mt = Translator(args.opus)
    print('Loaded', time.perf_counter() - start, flush=True)
    records, examples = [], {}
    for d in docs:
        source = ' '.join(d['sentences'][:2])
        texts, outcomes = [], []
        for value in range(16):
            bits = f'{value:04b}'
            with redirect_stdout(io.StringIO()):
                result = sender(source, bits, **PARAMS)
            text = result['stego_text']
            texts.append(text)
            if value == 0:
                examples[d['id']] = (source, text)
            outcomes.append(dict(encoded=result['encoded_message'][:4] == bits, clean=decode(text)))
        unique = list(dict.fromkeys(texts))
        lengths = [len(mt.tokenizer(s).input_ids) for s in unique]
        if max(lengths) > 256:
            raise ValueError('Translation input too long')
        translated = dict(zip(unique, mt.translate(unique, batch_size=8, max_new_tokens=256), strict=True))
        for text, outcome in zip(texts, outcomes, strict=True):
            outcome['mt'] = decode(translated[text])
        records.append(dict(id=d['id'], unique=len(unique), mt_tokens_max=max(lengths), outcomes=outcomes))
        report = dict(articles=records, unique_decodes=decode.cache_info().currsize,
                      versions={m:version(m) for m in ['torch','transformers','nltk']},
                      seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
        (args.checkout/'examples.json').write_text(json.dumps(examples, ensure_ascii=False, indent=2)+'\n')
        print(d['id'], len(unique), report['seconds'], flush=True)


if __name__ == '__main__':
    main()
