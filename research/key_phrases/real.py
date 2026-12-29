"""S57-I-R. Anonymous numeric results only, no source or generated strings."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from statistics import median
import time

import numpy as np

from research.prose_topics.measure import sample
from wassermark.word_index import WordIndex, LABEL, suffix
from wassermark.prose_topics import topics
from wassermark.live_mark import MarkError

HERE = Path(__file__).parent


def outcome(reader, text, raw):
    d = reader.detect(text)
    return 0 if not d["detected"] else 1 if d["hex"] == raw.hex() else -1


def trial(body, key, raw):
    w = WordIndex(key)
    start = time.process_time()
    try:
        answer = w.write(body, raw)
    except MarkError as e:
        if not str(e).startswith("Не удалось собрать указатель"):
            raise
        return dict(ok=False, write_ms=round((time.process_time()-start)*1000,3))
    write = time.process_time()-start
    text, selected = answer["text"], answer["selected"]
    assert text.startswith(body+"\n\n") and suffix(text) == selected
    reader = WordIndex(key)
    start = time.process_time()
    exact = outcome(reader, text, raw)
    delay = time.process_time()-start
    assert exact == 1
    assert not reader.detect(body)["detected"]
    words = list(re.finditer(r"[а-яё]+",body,re.I))
    m = words[len(words)//2]
    inserted = "обычно" if m[0].lower() != "обычно" else "иначе"
    edited = text[:m.start()] + inserted + text[m.end():]
    wrong = "автомобиль" if "автомобиль" not in selected else "физика"
    changed = selected.copy()
    changed[len(changed)//2] = wrong
    changed_text = body + "\n\n" + LABEL + ": " + ", ".join(changed) + "."
    retyped = re.sub(r"[^\w]+"," ",text.upper().replace("Ё","Е"))
    return dict(ok=True, write_ms=round(write*1000,3), read_ms=round(delay*1000,4),
                size=len(selected), body=outcome(reader,edited,raw),
                index=outcome(reader,changed_text,raw), retype=outcome(reader,retyped,raw))


def run(folder, name, num):
    vec = json.loads((HERE.parent/"prose_topics/count_vectors.json").read_text())[name]
    root = np.random.default_rng(575780)
    keys = [root.bytes(32) for _ in range(3)]
    rows = []
    for i, (ix, text) in enumerate(sample(folder, name)):
        terms = topics(text)
        if ix != vec['index'][i] or len(terms) != vec["k3"][i]:
            raise ValueError(f"{name}, corpus mismatch at {ix}")
        base = dict(id=ix, n=len(terms))
        records = []
        for j,key in enumerate(keys):
            rng = np.random.default_rng([575781, num, i, j])
            control = None
            if len(terms)>=6:
                usual = text + "\n\n"+LABEL+": "+", ".join(terms[:6])+"."
                control = WordIndex(key).detect(usual)["detected"]
            rec = dict(control=control)
            for family, raw in (("letters",bytes(rng.integers(97,123,2,dtype="u1"))),
                                ("binary",rng.bytes(2))):
                rec[family] = trial(text, key, raw)
            records.append(rec)
        rows.append(dict(base,keys=records))
        if (i+1)%25 == 0:
            print(name, i+1, flush=True)
    assert len(rows)==200
    return rows


def summary(rows, num):
    gen = np.random.default_rng([575783,num])
    idx = gen.integers(len(rows),size=(20_000,len(rows)))
    ctrls = [r["control"] for row in rows for r in row["keys"] if r["control"] is not None]
    result = dict(controls={"n":len(ctrls),"false":sum(ctrls)})
    for family in ("letters","binary"):
        flat = [k[family] for row in rows for k in row["keys"]]
        matrix = np.array([r["ok"] for r in flat]).reshape(-1,3)
        interval = np.percentile(matrix.mean(axis=1)[idx].mean(axis=1),[2.5,97.5]).tolist()
        hits = [r for r in flat if r["ok"]]
        result[family] = dict(n=len(flat), hits=len(hits), per_key=matrix.sum(axis=0).tolist(),
            low=interval[0],high=interval[1],median_terms=median(r['size'] for r in hits),
            write_ms=np.percentile([r['write_ms'] for r in flat],[50,95]).tolist(),
            read_ms=np.percentile([r['read_ms'] for r in hits],[50,95]).tolist(),
            edits={k:dict(Counter(r[k] for r in hits)) for k in ('body','index','retype')})
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    opt = cli.parse_args()
    outputs = {}
    for j,name in enumerate(("danet","gazeta")):
        data = run(opt.source,name,j)
        (HERE/(name+'_rows.json')).write_text(json.dumps(data,separators=(',',':'))+'\n')
        outputs[name] = summary(data,j)
        print(name,outputs[name],flush=True)
    (HERE/"real_results.json").write_text(json.dumps(outputs,indent=2)+'\n')
