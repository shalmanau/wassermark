"""Rejoin the same B6 IDs to their complete English and Russian source texts."""
import argparse
import json
from pathlib import Path
import pyarrow.parquet as pq

from research.false_positive.prepare import digest, NAMES
from wassermark.wordcode import words


def run(corpus, source, out, meta):
    spec=json.loads((Path(__file__).parents[1]/"false_positive/data.json").read_bytes())
    assert digest(source)==spec["data_sha256"]
    en, ru=corpus/"HC3-en.jsonl",corpus/"HC3-ru.parquet"
    assert digest(en)==spec["en_sha256"] and digest(ru)==spec["ru_sha256"]
    rows=[json.loads(line) for line in en.read_text().splitlines()]
    trans=pq.read_table(ru,columns=["id","human_answers","chatgpt_answers"],use_threads=False)
    assert len(rows)==len(trans)==24322
    with out.open("x") as stream:
        for record in map(json.loads,source.read_text().splitlines()):
            i=record["id"]
            assert int(trans.column("id")[i].as_py())==i
            texts=[rows[i][k][0] for k in ("human_answers","chatgpt_answers")]
            texts += [trans.column(k)[i].as_py()[0] for k in ("human_answers","chatgpt_answers")]
            raw=dict(id=i,**dict(zip(NAMES,texts,strict=True)))
            assert all(record[k]==" ".join(words(raw[k])[:160]) for k in NAMES)
            stream.write(json.dumps(raw,ensure_ascii=False)+"\n")
    spec["full_sha256"]=digest(out)
    meta.write_text(json.dumps(spec,indent=2)+"\n")
    print(spec["full_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","source","out","meta"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
