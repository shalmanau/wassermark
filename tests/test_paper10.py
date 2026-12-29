"""Integrity checks for the R10c public pixel experiment. No OCR engine required."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT/"research"/"paper10"


def load(name):
    return json.loads((PAPER/name).read_bytes())


def test_public_pdf_is_frozen_and_transcripts_are_complete():
    trace=load("transcripts.json")
    demo=trace["documents"]["demo"]
    pdf=ROOT/"output"/"pdf"/"s30-lesson.pdf"
    frozen=(PAPER/"frozen.sha256").read_text().splitlines()[0].split()[0]
    assert hashlib.sha256(pdf.read_bytes()).hexdigest()==demo["pdf"]==frozen
    labels={"control","demo"}|{f"h{i:02d}" for i in range(12)}
    assert set(trace["documents"])==labels
    for label,record in trace["documents"].items():
        langs=("ru","en","full") if label=="demo" else ("ru","en")
        assert set(record["trials"])=={
            f"{page}_{lang}_{dpi}" for page in (1,2) for lang in langs for dpi in (150,300)
        }
        for item in record["trials"].values():
            assert ("ocr" in item)!=("skip" in item)
            if "ocr" in item:
                assert len(item["pixels"])==64 and min(item["shape"])>0


def test_audit_counts_all_failures_and_exact_bytes():
    audit=load("audit.json")
    expected=dict(demo=8,edited=8,typed=4,typed_edited=4,full=4,control=8,holdout=96)
    assert Counter(row["group"] for row in audit["rows"])==expected
    for group,n in expected.items():
        subset=[r for r in audit["rows"] if r["group"]==group]
        assert len(subset)==len({(r["label"],r["page"],r["lang"],r["dpi"]) for r in subset})==n
        assert Counter(r["status"] for r in subset)==audit["summary"][group]
        for r in subset:
            if r["label"]=="demo":
                assert r["expected"]==("07ea" if r["page"]==1 else "парк".encode().hex())
            if r.get("detected"):
                ok=r["hex"]==r["expected"] and r["bits"]==4*len(r["expected"] or "")
                assert (r["status"]=="correct")==ok
                assert r["p"]<=audit["alpha"]
            else:
                assert r["status"]!="correct"
    assert len(audit["holdout_by_condition"])==8
    for counts in audit["holdout_by_condition"].values():
        assert sum(counts.values())==12


def test_edits_not_invented_when_ocr_drops_a_word():
    pytest.importorskip("reportlab")
    from research.paper10.audit import edits,words,distance
    assert edits("Легкую сумку",1,"ru")=="тяжёлую сумку"
    assert edits("легкую лёгкую",1,"ru") is None
    assert edits("Sergey's wig",2,"en")=="Andrew's wig"
    assert edits("Sergcy bought it",2,"en") is None
    assert edits("lightweightbox",1,"en") is None
    assert distance(words("Лёгкую, тяжёлую!"),words("легкую тяжелую"))==0
    assert distance(words("a   small box."),words("a bag"))==2


def test_public_demo_has_same_messages_after_the_typed_edits():
    pytest.importorskip("reportlab")
    from research.paper10.audit import edits,read
    from research.paper10.sheet import DEMO,Lesson
    from wassermark.exercise_reader import CompleteExerciseReader,ExerciseKey
    with pytest.raises(ValueError):
        Lesson(2039,2026,"длинное")
    with pytest.raises(ValueError):
        Lesson(2039,65536,"x")
    reader=CompleteExerciseReader(None,ExerciseKey.demo(2039))
    for (page,lang),source in DEMO.passages().items():
        for text in (source,edits(source,page,lang)):
            result=read(reader,text)
            assert result["detected"]
            assert result["hex"]==DEMO.expected(page).hex()
