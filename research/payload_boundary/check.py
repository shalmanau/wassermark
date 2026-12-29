"""Run S38-E with published R4 answers only."""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import statistics
import sys
import time

from research.payload_boundary.boundary import BoundaryPayload
from research.payload_boundary.evaluate import attempts
from research.payload_boundary.negative import HERE
from research.payload_boundary.reader import ALPHAS, KEYS, secret
from wassermark.prose_generate import vocabulary
from wassermark.prose_payload import ProsePayload, select


def check(vocab, dest):
    tok = vocabulary(vocab)
    source = json.loads((HERE.parent/"ordinary_prose/answers.json").read_bytes())
    rows = json.loads(gzip.decompress((HERE/"decisions.json.gz").read_bytes()))[:48]
    profiles = {k:{"A":ProsePayload(tok,secret(k)),
                   "H":BoundaryPayload(tok,secret(k))} for k in KEYS}
    samples = defaultdict(list)
    checked = Counter()
    pairs = list(zip(source,rows,strict=True))
    for phase in range(4):
        for i, (input_row, archive) in enumerate(pairs):
            k = input_row["key"]
            group = "ru" if input_row["model"]=="ar4" else "en"
            for j,(view,key) in enumerate((("clean","text"),("natural","natural"))):
                text = input_row[key]
                if not text:
                    raise ValueError("missing R4 response")
                for name in ("AH" if (phase+i+j)%2==0 else "HA"):
                    reader = profiles[k][name]
                    start = time.process_time_ns()
                    decision = reader.candidates(text)
                    _ = select(decision,alpha=.01)
                    elapsed = time.process_time_ns()-start
                    if phase:
                        samples[group,name].append(elapsed/1.e6)
                    else:
                        want = attempts(archive,view,name)
                        if (want!=decision or
                            any(select(want,alpha=a)!=select(decision,alpha=a) for a in ALPHAS)):
                            raise ValueError("reader drift")
                        checked[group,name] += 1
    result = {lang:{name:dict(n=checked[lang,name],runs=len(s),median_ms=statistics.median(s),
                              total_ms=sum(s)) for (tag,name),s in samples.items() if tag==lang}
              for lang in ("ru","en")}
    dest.write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    check(*map(Path,sys.argv[1:3]))
