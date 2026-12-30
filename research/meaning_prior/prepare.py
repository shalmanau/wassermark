"""Populate a separate cache of sentence-level transformations for the M87 pilot."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

from wassermark.encoders import Translator, batches

EVIDENCE = Path(__file__).parents[1] / 'abstract_s84' / 'evidence'
CORPUS_SHA = 'd53e92f41a26ff8cd63d73cbdd3d7e1db2541a4104bdd99397a57e4d76b055c5'
N = 15


def load_corpus(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CORPUS_SHA:
        raise ValueError('Different S84 article snapshot')
    docs = json.loads(raw)
    if len(set(d['url'] for d in docs)) != 24:
        raise ValueError('Duplicate document')
    for lang in ('ru', 'en'):
        for i, d in enumerate(x for x in docs if x['lang'] == lang):
            d['train'] = i < 6
        for kind in ('mt', 'rephrase'):
            data = json.loads((EVIDENCE / f'{lang}-{kind}.json').read_bytes())
            for d in docs:
                if d['lang'] == lang:
                    d[kind] = [data[hashlib.sha256(s.encode()).hexdigest()] for s in d['sentences']]
    return docs


def t5_transform(model, texts):
    import torch

    x = [('paraphrase: ' if model.lang == 'en' else '') + s for s in texts]
    batch = model.tok(x, padding=True, truncation=False, return_tensors='pt')
    with torch.inference_mode():
        out = model.model.generate(**batch, do_sample=False, num_beams=1,
                                   encoder_no_repeat_ngram_size=6, max_new_tokens=96)
    return model.tok.batch_decode(out, skip_special_tokens=True)


def fill(docs, models, folder, kind, lang):
    import torch
    from research.rewriting.generate import Paraphraser

    start = time.perf_counter()
    cpu = time.process_time()
    path = folder / f'{lang}-{kind}.json'
    if path.exists():
        return
    selected = [d for d in docs if d['lang'] == lang and (kind == 'mt' or not d['train'])]
    texts = list(dict.fromkeys(t for d in selected for t in d['rephrase'][:N]))
    if kind == 'mt':
        model = Translator(models / ('ru-en' if lang == 'ru' else 'en-ru'))
    else:
        model = Paraphraser(models / ('ru-t5' if lang == 'ru' else 'paws-t5'), lang)
        torch.ao.quantization.quantize_dynamic(model.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    data = {}
    for _, batch in batches(texts, 12 if kind == 'mt' else 24):
        outputs = (model.translate(batch, batch_size=12, max_new_tokens=160)
                   if kind == 'mt' else t5_transform(model, batch))
        data.update(zip(batch, outputs, strict=True))
        print(kind, lang, len(data), round(time.perf_counter()-start, 2), flush=True)
    record = dict(data=data, seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu)
    path.write_text(json.dumps(record, ensure_ascii=False))
    print(path, len(data), record['seconds'], record['cpu_seconds'], flush=True)


def main():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus', type=Path)
    parser.add_argument('models', type=Path)
    parser.add_argument('cache', type=Path)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    docs = load_corpus(args.corpus)
    for kind in ('mt', 'rephrase'):
        for lang in ('ru', 'en'):
            fill(docs, args.models, args.cache, kind, lang)
            gc.collect()


if __name__ == '__main__':
    main()
