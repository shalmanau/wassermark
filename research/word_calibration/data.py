"""Reconstruct the two disjoint halves without publishing source text."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq

from research.lexical.coverage import hc3
from research.false_positive.prepare import digest
from wassermark.wordcode import lexical_text

HERE=Path(__file__).parent
WIKI="https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.ru/train-00010-of-00021.parquet"
WIKI_SHA="f480c34cd725c63ce276a322ac2f06aa97c3b356c4574a94fb5a273a1501857b"
GROUPS=("human","chat","wiki")


def fingerprint(text):
    return sha256(" ".join(lexical_text(text).split()[:160]).encode()).digest()


def select(root,prior,wiki,dest):
    info=json.loads((HERE.parent/"sentence_payload/data.json").read_bytes())
    assert digest(prior)==info["full_sha256"] and digest(wiki)==WIKI_SHA
    assert digest(root/"HC3-ru.parquet")==info["ru_sha256"]
    first,idx=hc3(root)
    seen={fingerprint(t) for items in first.values() for t in items}
    blocked=set(idx)
    for line in prior.read_text().splitlines():
        obj=json.loads(line)
        blocked.add(obj["id"])
        seen.update(fingerprint(obj[g]) for g in info["groups"])
    table=pq.read_table(root/"HC3-ru.parquet",columns=["id","human_answers","chatgpt_answers"],use_threads=False)
    rows={g:[] for g in GROUPS}
    for i in np.random.default_rng(634863).permutation(table.num_rows).tolist():
        if i in blocked:
            continue
        assert int(table.column("id")[i].as_py())==i
        parts=[table.column(c)[i].as_py() for c in ("human_answers","chatgpt_answers")]
        original=[a[0] if a else "" for a in parts]
        if not all(t and len(lexical_text(t).split())>=30 for t in original):
            continue
        codes=set(map(fingerprint,original))
        if len(codes)!=2 or codes&seen:
            continue
        seen.update(codes)
        for g,t in zip(GROUPS[:2],original,strict=True):
            rows[g].append([i,t])
        if len(rows['human'])>=12000:
            break
    del table
    table=pq.read_table(wiki,columns=["id","text"],use_threads=False)
    assert table.num_rows==92622
    for i in np.random.default_rng(634867).permutation(table.num_rows).tolist():
        t=" ".join(lexical_text(table.column('text')[i].as_py()).split()[:160])
        if len(t.split())<30:
            continue
        code=fingerprint(t)
        if code in seen:
            continue
        seen.add(code)
        rows["wiki"].append([str(table.column('id')[i].as_py()),t])
        if len(rows["wiki"])>=12000:
            break
    del table
    n=min(map(len,rows.values()))//2
    dest.mkdir(parents=True,exist_ok=True)
    spec=dict(half=n,wiki_sha256=WIKI_SHA,previous=info["full_sha256"],groups={})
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
