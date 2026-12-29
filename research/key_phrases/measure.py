"""Conditional capacity by n. Artificial independent label strings, no corpus texts."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from statistics import median
import time

import numpy as np

from wassermark.word_index import WordIndex, LABEL, MAX_TERMS

HERE = Path(__file__).parent
TERMS = ("архив фотография экспедиция карта станция музей альбом музыка площадь коллекция "
         "поезд библиотека печать переписка мелодия запись гитара гравюра холст парус "
         "башня фонарь лодка песня").split()
assert len(set(TERMS)) == MAX_TERMS


def simulate():
    rows = []
    for n in range(MAX_TERMS+1):
        for seed in range(3):
            rng = np.random.default_rng([575778, n, seed])
            key = rng.bytes(32)
            for family in ("letters", "binary"):
                for case in range(2):
                    raw = rng.bytes(2) if family == "binary" else bytes(rng.integers(97, 123, size=2, dtype="u1"))
                    t = time.process_time()
                    result = WordIndex(key).find(TERMS[:n], raw)
                    elapsed = time.process_time() - t
                    entry = dict(n=n, seed=seed, family=family, case=case, hex=raw.hex(),
                                 size=len(result or []), cpu_ms=round(1000*elapsed, 3))
                    if result:
                        text = "Задание для урока. " + LABEL + " " + " ".join(result)
                        t = time.process_time()
                        read = WordIndex(key).detect(text)
                        entry["read_ms"] = round((time.process_time()-t)*1000, 4)
                        assert read["detected"] and read["hex"] == raw.hex()
                        assert WordIndex(key).detect(text.upper().replace("Ё", "Е"))["hex"] == raw.hex()
                        assert WordIndex(key).detect(text.replace("урока","ученика"))["hex"] == raw.hex()
                        assert not WordIndex(key).detect("Задание для урока.")["detected"]
                    rows.append(entry)
    return rows


def summary(rows, counts):
    result = {}
    for family in ('letters','binary'):
        subset = [r for r in rows if r["family"] == family]
        weights = Counter(min(MAX_TERMS,n) for n in counts)
        effective = [r for r in subset for _ in range(weights[r["n"]])]
        assert len(effective) == 6*len(counts)
        hits = [r for r in effective if r["size"]]
        result[family] = dict(n_source=len(counts), opportunities=len(effective),
            projected=len(hits)/len(effective), median_terms=median(r['size'] for r in hits),
            median_write_ms=median(r['cpu_ms'] for r in effective),
            p95_write_ms=float(np.percentile([r['cpu_ms'] for r in effective],95)),
            median_read_ms=median(r['read_ms'] for r in hits))
    return result


if __name__ == "__main__":
    data = simulate()
    (HERE/"trials.json").write_text(json.dumps(data, indent=2)+"\n")
    root = HERE.parent/"prose_topics"
    counts = json.loads((root/"counts.json").read_text())
    output = {}
    for source in ("danet", "gazeta"):
        histogram = counts[source]["distribution"]
        output[source] = summary(data, [int(key) for key,count in histogram.items() for _ in range(count)])
    if (root/"count_vectors.json").exists():
        for source, row in json.loads((root/"count_vectors.json").read_text()).items():
            output[source+"_filtered"] = summary(data, row["k3"])
    print(json.dumps(output,indent=2))
    (HERE/"results.json").write_text(json.dumps(output,indent=2)+"\n")
