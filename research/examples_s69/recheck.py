"""Repeat all checks on published responses, without models or scratch files."""

from pathlib import Path
from tempfile import TemporaryDirectory

from . import audit
from .trial import JUDGES, QUESTIONS, cases, dump


def check():
    here = Path(__file__).parent
    records = audit.load(here/"outputs.json")
    assert len(records)==48
    for row,(key,i,raw,k,values,lang,text) in zip(records,cases(),strict=True):
        assert (row["key"],row["seed"],row["raw"],row["ids"],row["lang"],row["source"]) == (
            key,69000+i,raw.hex(),sorted(values),lang,text)
    ref = audit.load(here/"summary.json")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for j in JUDGES:
            group = sorted((r for r in records if r.get("judge")==j),key=lambda r:r["id"])
            dump(folder/"blind"/(j+".json"),[r["key"] for r in group])
            grades = [{f:r[f] for f in ("id","grade","note","retell","translated")} for r in group]
            dump(folder/"blind"/j/"grades.json",grades)
        for lang in QUESTIONS:
            dump(folder/f"marian-{lang}.json",dict(meta=ref["meta"][lang],
                 outputs={r["key"]:r["marian"] for r in records if r["lang"]==lang}))
        audit.audit_texts(folder,folder)
        assert audit.load(folder/"summary.json")["results"]==ref["results"]
        assert audit.load(folder/"outputs.json")==records


if __name__=="__main__":
    check()
