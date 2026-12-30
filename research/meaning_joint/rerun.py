"""Fresh OPUS run on the chosen final article. No substitutions supplied to MT."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from research.meaning_prior.prepare import N, load_corpus
from wassermark.abstract_code import split
from wassermark.encoders import Translator
from .codec import Reader, SEEDS, choices
from .editor import unpack
from .prepare import tidy
from .run import load_maps, selected


def delivered_text(d, edited, mask):
    source = list(map(tidy, d['sentences']))
    pool = [[source[i]] + group for i, group in enumerate(edited)]
    return ' '.join(selected(pool, source[N:], mask))


def fresh_mt(translator, text):
    return translator.translate(split(text), batch_size=12, max_new_tokens=160)


def main():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'joint', 'editor', 'report', 'model', 'samples', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    start, cpu = time.perf_counter(), time.process_time()
    docs = load_corpus(args.corpus)
    edits = unpack(docs)
    docs = {d['id']:d for d in docs}
    lookup = load_maps(args.joint, args.editor)[0]['ru']['mt']
    report = json.loads(args.report.read_text())
    model = Translator(args.model)
    reader = Reader(SEEDS[0], 7)
    samples, records = {}, {}
    for d in report['articles']:
        key = d['id']
        chosen = next(r for r in d['pools']['full']['records'] if
                      r['seed'] == SEEDS[0] and r['check'] == 7 and r['method'] == 'pair')
        pair = next(((value, code) for value, code in enumerate(chosen['masks']) if code >= 0), None)
        if pair is None:
            records[key] = dict(missing=True)
            continue
        value, code = pair
        text = delivered_text(docs[key], edits[key], code)
        translated = fresh_mt(model, text)
        parts = split(text)
        ref = [lookup[s] for s in parts]
        answer = ' '.join(translated)
        assert reader(text) == reader(' '.join(ref)) == value
        diff = [i+1 for i,(a,b) in enumerate(zip(ref, translated, strict=True)) if a!=b]
        lengths = [len(model.tokenizer(s).input_ids) for s in parts]
        samples[key] = dict(clean=text, fresh=answer, parts=parts, translations=translated)
        records[key] = dict(value=value, choices=choices(code), clean=reader(text), fresh=reader(answer),
                            changed_phrases=diff, phrases=len(parts), max_source_tokens=max(lengths),
                            clipped=sum(n>256 for n in lengths),
                            input_sha256=hashlib.sha256(text.encode()).hexdigest(),
                            fresh_sha256=hashlib.sha256(answer.encode()).hexdigest())
        print(key, len(parts), len(diff), flush=True)
    args.samples.write_text(json.dumps(samples, ensure_ascii=False, indent=2)+'\n')
    output = dict(articles=records, seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu)
    args.output.write_text(json.dumps(output, indent=2)+'\n')


if __name__ == '__main__':
    main()
