"""Reconstruct the two English calibration halves without publishing source text."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from research.lexical.coverage import hc3
from research.false_positive.prepare import digest
from research.word_calibration.data import fingerprint
from wassermark.wordcode import words


def select(root,prior,dest):
    info=json.loads((Path(__file__).parents[1]/"sentence_payload/data.json").read_bytes())
    assert digest(prior)==info["full_sha256"] and digest(root/"HC3-en.jsonl")==info["en_sha256"]
    first,idx=hc3(root)
    seen={fingerprint(t) for items in first.values() for t in items}
    blocked=set(idx)
    for line in prior.read_text().splitlines():
        obj=json.loads(line)
        blocked.add(obj["id"])
        seen.update(fingerprint(obj[g]) for g in info["groups"])
    table=list(map(json.loads,(root/"HC3-en.jsonl").read_bytes().splitlines()))
    rows={'human':[],'chat':[]}
    for i in np.random.default_rng(635429).permutation(len(table)).tolist():
        if i in blocked:
            continue
        parts=[table[i][c] for c in ("human_answers","chatgpt_answers")]
        original=[a[0] if a else "" for a in parts]
        if not all(t and len(words(t))>=30 for t in original):
            continue
        codes=set(map(fingerprint,original))
        if len(codes)!=2 or codes&seen:
            continue
        seen.update(codes)
        for g,t in zip(rows,original,strict=True):
            rows[g].append([i,t])
        if len(rows['human'])>=12000:
            break
    n=min(map(len,rows.values()))//2
    dest.mkdir(parents=True,exist_ok=True)
    spec=dict(half=n,english=info["en_sha256"],previous=info["full_sha256"],groups={})
    for g,data in rows.items():
        subset=data[:2*n]
        file=dest/(g+".json")
        file.write_text(json.dumps(subset,ensure_ascii=False,separators=(',',':')))
        ids=json.dumps([s[0] for s in subset],separators=(',',':'))
        spec['groups'][g]=dict(n=len(subset),sha=digest(file),ids=sha256(ids.encode()).hexdigest())
    (dest/"data.json").write_text(json.dumps(spec,indent=2)+"\n")
    print(spec,flush=True)


if __name__=="__main__":
    select(*map(Path,sys.argv[1:]))
