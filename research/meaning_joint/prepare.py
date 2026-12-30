"""Cache only transformations of exact proposed sentence strings, never article IDs."""
import argparse
import gc
import json
from pathlib import Path
import re
import time

from research.meaning_prior.prepare import N, load_corpus, t5_transform
from wassermark.encoders import Translator, batches


def tidy(text):
    return re.sub(r'\s+([.,!?:])', r'\1', ' '.join(text.split()))


def raw(doc):
    return doc['sentences'] + doc['rephrase'][:N]


def prior(docs, cache, lang, kind):
    if kind not in ('mt', 'rephrase'):
        return {}
    data = json.loads((cache / f'{lang}-{kind}.json').read_text())['data']
    for d in docs:
        if d['lang'] == lang:
            data.update(zip(d['sentences'], d[kind], strict=True))
    return data


def fill(docs, models, cache, folder, kind, lang):
    import torch
    from research.rewriting.generate import Paraphraser

    start, cpu = time.perf_counter(), time.process_time()
    path = folder / f'{lang}-{kind}.json'
    if path.exists():
        return
    selected = [d for d in docs if d['lang'] == lang and not d['train']]
    texts = list(dict.fromkeys(tidy(t) for d in selected for t in raw(d)))
    if kind == 'back':
        mt = json.loads((folder / f'{lang}-mt.json').read_text())['data']
        texts = list(dict.fromkeys(mt[s] for s in texts))
    known = prior(docs, cache, lang, kind)
    data = {t: known[t] for t in texts if t in known}
    missed = [t for t in texts if t not in known]
    print(kind, lang, 'total', len(texts), 'missing', len(missed), flush=True)
    if missed:
        if kind == 'rephrase':
            model = Paraphraser(models / ('ru-t5' if lang == 'ru' else 'paws-t5'), lang)
            torch.ao.quantization.quantize_dynamic(model.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
        else:
            ru = (lang == 'ru') != (kind == 'back')
            model = Translator(models / ('ru-en' if ru else 'en-ru'))
        for _, batch in batches(missed, 12):
            outputs = (t5_transform(model, batch) if kind == 'rephrase' else
                       model.translate(batch, batch_size=12, max_new_tokens=160,
                                       beams=3 if kind == 'beam' else 1))
            data.update(zip(batch, outputs, strict=True))
            print(kind, lang, len(data), round(time.perf_counter()-start, 2), flush=True)
    record = dict(data=data, missing=len(missed), seconds=time.perf_counter()-start,
                  cpu_seconds=time.process_time()-cpu)
    path.write_text(json.dumps(record, ensure_ascii=False))
    print(path, len(data), record['seconds'], record['cpu_seconds'], flush=True)


def main():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'models', 'prior', 'cache'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    docs = load_corpus(args.corpus)
    for kind in ('mt', 'rephrase', 'back', 'beam'):
        for lang in ('ru', 'en'):
            fill(docs, args.models, args.prior, args.cache, kind, lang)
            gc.collect()


if __name__ == '__main__':
    main()
