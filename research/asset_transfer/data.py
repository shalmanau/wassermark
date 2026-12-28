"""Frozen offline English ASSET subsets. No text is published by this module."""
import hashlib
import re
import numpy as np
from wassermark.sentence_payload import segments
from wassermark.wordcode import words

REV="c7f2fa4bae55ae656091805d4416c1374582bb4e"
DIGEST={"validation":"c1a7c5589867ccdb9a3b2af55c9a4c1d732f795a32496db3afc2a1f2eec0ab0b",
        "test":"902a88c34f2cbd185cf06419cdd3caff4979d28ad5977fe18a684992f5181852"}
NEG={"no","not","none","nothing","neither","nor","never","without","cannot",
     "nobody","nowhere","hardly","rarely","seldom"}


def read(root,split):
    import pyarrow.parquet as pq
    name=split+"-00000-of-00001.parquet"
    path=root/name
    if not path.exists():
        import requests
        url=f"https://huggingface.co/datasets/facebook/asset/resolve/{REV}/simplification/{name}"
        r=requests.get(url,timeout=60)
        r.raise_for_status()
        assert hashlib.sha256(r.content).hexdigest()==DIGEST[split]
        root.mkdir(exist_ok=True,parents=True)
        path.write_bytes(r.content)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==DIGEST[split]
    rows=pq.read_table(path,use_threads=False).to_pylist()
    assert len(rows)==dict(validation=2000,test=359)[split]
    return rows


def valid(text):
    return bool(re.search(r'''[.?!…]["'”’)]*\s*$''',text)) and len(words(text))>=4 and len(segments(text))==1


def constraints(text):
    return (re.findall(r"[0-9]+",text),
            bool(NEG.intersection(words(text)) or re.search(r"n['’]t\b",text,re.I)))


def material(root,split):
    blocked=set()
    if split=="test":
        blocked={tuple(words(r["original"])) for r in read(root,"validation")}
    out=[]
    for j,row in enumerate(read(root,split)):
        s=row["original"].strip()
        versions=[v.strip() for v in row["simplifications"]]
        assert len(versions)==10
        held=versions[-1]
        k=tuple(words(s))
        if k in blocked or not valid(s) or not valid(held) or words(s)==words(held):
            continue
        blocked.add(k)
        seen={k,tuple(words(held))}
        targets=[s]
        for x in versions[:8]:
            u=tuple(words(x))
            if u not in seen and valid(x):
                targets.append(x)
                seen.add(u)
        strict=[v for v in targets if constraints(v)==constraints(s)]
        out.append(dict(id=j,held=held,all=targets,strict=strict,pair=targets[:2]))
        if len(out)==240 and split=="validation":
            break
    return out


def fingerprint(rows):
    return hashlib.sha256(np.asarray([r["id"] for r in rows],dtype="<u4").tobytes()).hexdigest()
