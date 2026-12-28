"""S3b. Evaluate candidate selection from C1 outputs without generating new text."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from research.choice_payload.pair import Direction, READ, integrate, laws, planes, quality

LANGUAGES = ('en', 'de', 'ru')
MODELS = ('distilgpt2', 'mdlm')
SEEDS = range(790101, 790133)


def load(folder, model, device):
    summary = json.loads((folder/'cards.json').read_text())
    key = model+'-completion'
    files = [folder/(model+'.jsonl'), folder/(key+'.npz'), folder/'cards.json']
    records = [json.loads(v) for v in files[0].read_text().splitlines()]
    names = [r['id'] for r in records[::4]]
    if (len(names) != 120 or len(set(names)) != 120 or len(records) != 480
            or summary['metadata']['device'] != device or summary['metadata']['variants'] != 4
            or not all((r['id'], r['variant']) == (names[i//4], i%4)
                       and len(r['completion_ids']) == 32 for i, r in enumerate(records))):
        raise ValueError('Wrong C1 input or order')
    text = {'en':[r['completion'] for r in records]}
    for lang in LANGUAGES[1:]:
        files.append(folder/(key+'-'+lang+'.json'))
        text[lang] = json.loads(files[-1].read_text())
    valid = {lang:np.array([bool(t.strip()) for t in values]).reshape(60, 2, 4)
             for lang, values in text.items()}
    with np.load(files[1], allow_pickle=False) as data:
        vectors = {}
        for lang in LANGUAGES:
            a = data[lang]
            if a.shape != (10, 12, 4, 384):
                raise ValueError('Wrong C1 tensors')
            vectors[lang] = a.reshape(60, 2, 4, 384).astype(float)
            norm = np.linalg.norm(vectors[lang], axis=-1, keepdims=True)
            if np.max(np.abs(norm-1)) > 1e-5 or not np.isfinite(norm).all():
                raise ValueError('Non-unit embeddings')
            vectors[lang] /= norm
    features = {'empty': ~valid['en'],
                'bad_utf8': np.array(['\ufffd' in t for t in text['en']]).reshape(60, 2, 4)}
    n_repeated = []
    for r in records:
        ids = r['completion_ids']
        triples = list(zip(ids, ids[1:], ids[2:]))
        n_repeated.append(len(triples)-len(set(triples)))
    n_repeated = np.array(n_repeated).reshape(60, 2, 4)
    features.update(any_repeat=n_repeated > 0, repeated_fraction=n_repeated/30)
    gen = summary['generators'][model]
    if gen['empty'] != features['empty'].sum() or not np.isclose(gen['repeat3'], features['repeated_fraction'].mean()):
        raise ValueError('C1 quality mismatch')
    metadata = dict(
        sha256={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
        generation_s=gen['seconds'], embedding_s=summary['embedding'][key],
        output_tokens=gen['generated_tokens'], generation_peak_mib=gen['peak_allocated_mib'],
        vocab=summary['metadata']['sources']['minilm'], device=summary['metadata']['device'],
        blanks={lang:int((~v).sum()) for lang, v in valid.items()},
        duplicate_sets=sum(len(set(text['en'][j:j+4])) < 4 for j in range(0, 480, 4)))
    return names, vectors, valid, features, metadata


def summarize(v):
    success = v['success']
    values = success.mean(axis=1)
    if not np.allclose(success+v['visible_error']+v['erased']+v['source_loss'], 1.):
        raise AssertionError('Probability accounting mismatch')
    return dict(success=float(success.mean()), failure=float(1.-success.mean()),
                visible_error=float(v['visible_error'].mean()),
                erased=float(v['erased'].mean()), source_loss=float(v['source_loss'].mean()),
                six_correct=float(success.reshape(-1, 10, 6).prod(axis=2).mean()),
                key_min=float(values.min()), key_max=float(values.max()),
                key_sd=float(values.std()))


def evaluate(folder, model, device):
    names, vectors, valid, features, metadata = load(folder, model, device)
    rows, scores = defaultdict(list), defaultdict(list)
    clocks = CounterTime()
    for seed in SEEDS:
        t = time.process_time()
        direction = Direction.from_seed(seed)
        clocks.add('directions', t)
        t = time.process_time()
        source = planes(vectors['en'], direction)
        clocks.add('encoder_projections', t)
        t = time.process_time()
        encoders = laws(source, valid['en'])
        clocks.add('all_selections', t)
        for method, p in encoders.items():
            rows[method].append(quality(p, features))
        for lang in LANGUAGES:
            t = time.process_time()
            view = source if lang == 'en' else planes(vectors[lang], direction)
            clocks.add('translated_projections', t)
            for method, p in encoders.items():
                scores[method, lang].append(
                    integrate(p, view[READ[method]], valid['en'], valid[lang]))
    quality_report = {}
    recovery, raw = {}, {}
    for method in READ:
        values = rows[method]
        quality_report[method] = {k:np.mean([r[k] for r in values], axis=0).tolist()
                                  for k in values[0]}
        recovery[method] = {}
        for lang in LANGUAGES:
            items = scores[method, lang]
            data = {k:np.stack([r[k] for r in items]) for k in items[0]}
            recovery[method][lang] = summarize(data)
            raw[method, lang] = data['success']
    return names, raw, dict(metadata=metadata, quality=quality_report, recovery=recovery,
                            cpu_s_for_all_directions=dict(clocks))


class CounterTime(defaultdict):
    def __init__(self):
        super().__init__(float)

    def add(self, name, start):
        self[name] += time.process_time()-start


def frequencies(width, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, width, size=(3000, width))
    counts = np.zeros_like(idx)
    np.add.at(counts, (np.arange(3000)[:, None], idx), 1)
    return counts/width


def bootstrap(delta, pair_weights, key_weights):
    if delta.shape != (32, 60):
        raise ValueError('Wrong number of keys or pairs')
    pairs = pair_weights @ delta.mean(axis=0)
    both = (pair_weights*(key_weights @ delta)).sum(axis=-1)
    return dict(delta=float(delta.mean()), pairs95=np.quantile(pairs, [.025, .975]).tolist(),
                both95=np.quantile(both, [.025, .975]).tolist())


def differences(raw):
    pw, kw = frequencies(60, 791201), frequencies(32, 791202)
    out = {}
    for lang in LANGUAGES:
        out[lang] = {}
        for competitor in READ:
            if competitor == 'proposed':
                continue
            delta = [v['proposed', lang] - v[competitor, lang] for v in raw]
            models = [float(d.mean()) for d in delta]
            interval = bootstrap(np.mean(delta, axis=0), pw, kw)
            out[lang][competitor] = dict(interval, by_model=dict(zip(MODELS, models)))
    return out


def main(args):
    groups, expected_names = {}, None
    for name, folder, device in [('gpu', args.gpu, 'cuda'), ('cpu', args.cpu, 'cpu')]:
        group, raw = {}, []
        for model in MODELS:
            names, observed, report = evaluate(folder, model, device)
            if expected_names is not None and names != expected_names:
                raise ValueError('Paired source IDs changed')
            expected_names = names
            group[model] = report
            raw.append(observed)
            print(name, model, [(lang, round(observed['proposed', lang].mean(), 5),
                                 round(observed['xor', lang].mean(), 5))
                                for lang in LANGUAGES], flush=True)
        group['proposed_minus_other'] = differences(raw)
        groups[name] = group
    primary = groups['gpu']
    mean_de = float(np.mean([primary[m]['recovery']['proposed']['de']['success'] for m in MODELS]))
    control = primary['proposed_minus_other']['de']['xor']
    gate = dict(recovery=mean_de >= .60, improvement=control['delta'] >= .02,
                paired_interval=control['pairs95'][0] > 0,
                per_model=min(control['by_model'].values()) > 0)
    result = dict(mean_gpu_de=mean_de, conditions=gate, passed=all(gate.values()),
                  seeds=[min(SEEDS), max(SEEDS)], numpy=np.__version__, **groups)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(mean_de, gate)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('gpu', 'cpu', 'out'):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())
