"""Read fixed S97 outputs after held-out transformation or a single free rewrite."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from wassermark.abstract_code import split
from .data import PROJECT, cached, sources
from .measure import mark
from .prepare import models
from .reader import final_reader, language
from .solver import surface
from .translations import configure


def attack(text, table):
    """The perturbation only sees the output text, not the sender's choices."""
    return ' '.join(table[s] for s in split(text))


def evaluate_group(key, rows, records, table, api, limit, channel):
    selected = [r for r in records if r['id']==key and r['mode']!='s89']
    codes = sorted({m for r in selected for m in r['masks'] if m>=0})
    texts = {m:attack(surface(rows,m), table) for m in codes}
    api.prime(texts.values(), limit, f'{channel}.{key}')
    canonical = api.canonical(limit)
    output = []
    for r in selected:
        reader = final_reader(r['seed'], r['bits'])
        counts, results = Counter(), []
        for target, code in enumerate(r['masks']):
            if code < 0:
                results.append('--')
                counts['sender_refusal'] += 1
                continue
            text = texts[code]
            mode = r.get('reader_mode',r['mode'])
            answer = mark(canonical.form(text,mode), reader)
            counts['sent'] += 1
            counts['russian'] += int(language(text)=='ru')
            counts['correct'] += int(answer==f'{target:02x}')
            counts['triple_correct'] += int(answer==f'{target:02x}' and all(
                r['trace'][ch][target*2:target*2+2]==answer for ch in ('clean','mt','back')))
            counts['reader_refusal'] += int(answer in ('..','!!'))
            counts['no_form'] += int(answer=='!!')
            counts['wrong'] += int(answer not in ('..','!!',f'{target:02x}'))
            results.append(answer)
        output.append(dict(id=key, mode=r['mode'], bits=r['bits'], seed=r['seed'],
                           stats=counts, trace=''.join(results)))
    return output


def retold(docs, api, data, path):
    supplied = json.loads(path.read_text())
    assert set(supplied)==set(data['samples'])
    result = []
    for key, sample in data['samples'].items():
        original = surface(docs[key], sample['code'])
        assert hashlib.sha256(original.encode()).hexdigest()==sample['sha256']
        text = supplied[key]
        assert isinstance(text, str) and text.strip() and text != original
        api.prime([text], data['depth'] if sample['mode']!='pivot' else 0, f'free.{key}')
        canonical = api.canonical(data['depth'])
        reader = final_reader(sample['seed'],sample['bits'])
        answer = mark(canonical.form(text,sample['mode']), reader)
        result.append(dict(id=key, mode=sample['mode'], before=len(split(original)),
                           after=len(split(text)), answer=answer,
                           correct=answer==f"{sample['value']:02x}",
                           sha256=hashlib.sha256(text.encode()).hexdigest()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','root','models','storage','output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('channel', choices=['beam','para','free'])
    parser.add_argument('--known', type=Path, default=PROJECT/'known.json')
    parser.add_argument('--texts', type=Path, default=PROJECT/'retold.json')
    args = parser.parse_args()
    configure()
    start, cpu = time.perf_counter(), time.process_time()
    docs = sources(args.corpus)
    api = models(args.root, args.models, args.storage)
    known = json.loads(args.known.read_text())

    def save(records):
        payload = dict(records=records, meta=api.metadata(), channel=args.channel,
                       depth=known['depth'], seconds=time.perf_counter()-start,
                       cpu_seconds=time.process_time()-cpu)
        args.output.write_text(json.dumps(payload, separators=(',',':'))+'\n')

    if args.channel == 'free':
        save(retold(docs, api, known, args.texts))
        return
    table = cached(args.root, 'beam' if args.channel=='beam' else 'rephrase')
    results = []
    for key, rows in docs.items():
        results.extend(evaluate_group(key, rows, known['records'], table, api,
                                      known['depth'], args.channel))
        save(results)
        print('finished', key, round(time.perf_counter()-start,2), round(time.process_time()-cpu,2),flush=True)


if __name__ == '__main__':
    main()
