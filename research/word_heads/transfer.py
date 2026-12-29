"""Read out the previously blind B5q panel with frozen labels and exact one-edit checks."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import sys
import time
import numpy as np
from wassermark.local_certificate import LocalCertificate
from wassermark.local_race import LocalRace
from wassermark.word_heads import HeadReader
from wassermark.prose_generate import vocabulary
from wassermark.wordcode import words
from .trial import HERE,LEVELS,local_p


def evaluate(root,tok,out):
    labels={x["sha256"]:x for g in json.loads((HERE.parent/"paired_prose/ratings.json").read_bytes()) for x in g}
    vocab=vocabulary(tok)
    records=[]
    summary=[]
    for family in ("ar","fast"):
        rows=[r for r in map(json.loads,(root/(family+".jsonl")).read_bytes().splitlines()) if r['arm']=="local"]
        assert len(rows)==12 and len({r["key"] for r in rows})==1
        race=LocalRace(vocab,np.random.default_rng([8,rows[0]["key"]]).bytes(32))
        baseline=LocalCertificate(race)
        r=HeadReader(race)
        part=[]
        for row in rows:
            text=row["text"]
            h=sha256(text.encode()).hexdigest()
            lab=labels[h]
            pos,before,after=lab["edit"]
            seq=words(text)
            assert seq[pos]==before
            seq[pos]=after
            edit=" ".join(seq)
            s=r.certify(text)
            b=baseline.bounds(text,k=6).summary()
            b7=max(b["delete"],b["syntax"]["sub"][-1],b["syntax"]["ins"][-1])
            assert r.detect(edit)<=s.substitution
            part.append(dict(model=family,sha=h,seed=row["key"],length=len(seq),
                             strict=lab["facts"]==lab["language"]==2,
                             heads=dict(clean=s.clean,edited=r.detect(edit),worst=s.worst),
                             local=dict(clean=local_p(race,text),edited=local_p(race,edit),worst=b7)))
        records.extend(part)
        for level in LEVELS:
            for name in ("local","heads"):
                rec={mode:sum(bool(z[name][mode]<=level) for z in part) for mode in ("clean","edited","worst")}
                joint=sum(bool(z["strict"] and z[name]["worst"]<=level) for z in part)
                entry=dict(family=family,level=level,mode=name,strict=sum(r['strict'] for r in part),joint=joint,**rec)
                print(entry,flush=True)
                summary.append(entry)
    out.write_text(json.dumps(dict(records=records,summary=summary),indent=2)+"\n")


if __name__=="__main__":
    evaluate(*map(Path,sys.argv[1:]))
