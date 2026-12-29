"""S41 deterministic stress test for a new unmarked text distribution."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import binomtest
from text_unidecode import unidecode

from wassermark import event_extra as lex
from wassermark.event_text import article
from wassermark.exercise_reader import ExerciseKey
from wassermark.prose_generate import vocabulary

from .reader import OverflowReader, read, Q
from .study import HERE, KEYS, LEVELS, summarize
from .translit import normalize, inventory


N = 3000
SEED = 637541


def controls():
    rng = np.random.default_rng(SEED)
    names, towns, items = lex.vocabulary()
    for _ in range(N):
        rows = tuple(zip(*(rng.choice(Q,4,replace=False).tolist() for _ in range(3)),strict=True))
        doc = " ".join(
            f"{unidecode(names[a]['ru'])} from {unidecode(towns[b]['ru'])} "
            f"orders {article(items[c]['en'])}." for a, b, c in rows
        )
        yield rows, doc


def inspect(tokenizer):
    readers = {key: OverflowReader(tokenizer, ExerciseKey.demo(key)) for key in KEYS}
    samples = Counter()
    measures = []
    counts = {key: {level: Counter() for level in LEVELS} for key in KEYS}
    for i, (truth, raw) in enumerate(controls()):
        t0 = time.process_time_ns()
        new = normalize(raw)
        measures.append((time.process_time_ns()-t0)/1000)
        samples["changed"] += raw != new
        clean = lex.extract(raw)
        converted = lex.extract(new)
        samples["original_4"] += clean == truth
        samples["converted_4"] += converted == truth
        samples["altered_rows"] += clean != converted
        samples["old_rows"] += sum((Counter(clean) & Counter(truth)).values())
        samples["new_rows"] += sum((Counter(converted) & Counter(truth)).values())
        samples["loss_4"] += clean == truth and converted != truth
        for key, reader in readers.items():
            base = reader.evaluate(raw)
            joint = reader.evaluate(new) if new != raw else base
            for level in LEVELS:
                old_hit, hit = base.decide(level), joint.decide(level)
                old_link = read(reader.events, clean, alpha=level)
                link = read(reader.events, converted, alpha=level) if clean != converted else old_link
                c = counts[key][level]
                c["joint_old"] += int(old_hit.detected)
                c["joint_new"] += int(hit.detected)
                c["joint_added"] += int(hit.detected and not old_hit.detected)
                c["joint_dropped"] += int(old_hit.detected and not hit.detected)
                c["linked_old"] += int(old_link.detected)
                c["linked_new"] += int(link.detected)
        if i % 500 == 499:
            print("finished", i+1, flush=True)
    assert i == N-1
    stats = {}
    for key in KEYS:
        stats[key] = {}
        for level in LEVELS:
            c = counts[key][level]
            test = binomtest(c["joint_new"], N, level, alternative="greater")
            interval = binomtest(c["joint_new"], N).proportion_ci(confidence_level=.95)
            stats[key][level] = dict(c, p=float(test.pvalue),
                adjusted=min(1., float(test.pvalue)*len(KEYS)*len(LEVELS)),
                ci=[float(interval.low), float(interval.high)])
    excess = any(s["adjusted"] <= .05 for t in stats.values() for s in t.values())
    return dict(n=N, seed=SEED, inventory=inventory(), samples=samples, stats=stats,
                excess=excess, preprocess=summarize(measures))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("tokenizer", type=Path)
    opt = parser.parse_args()
    res = inspect(vocabulary(opt.tokenizer))
    (HERE/"translit_controls.json").write_text(json.dumps(res, indent=2, allow_nan=False)+"\n")
    print(res)
