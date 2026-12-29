"""The S43 cut never uses a decoder or changes a preceding token."""
from research.stop_sentence.blind import trim, perm, REVIEW, MODES


def test_endpoint_is_optional_and_respects_common_short_forms():
    for text in ("", "Unfinished", "A prefix without punctuation", "A complete sentence.",
                 "As explained by Dr. Brown", "For instance e.g. fruit", "This is 1.5 times"):
        assert trim(text, True) == text
    for done in ("Check this.", "Really?", "A valid reply!", 'He says "Yes."', "Try a test.)"):
        raw = done + " One last incomplete claim"
        assert trim(raw, True) == done
        assert trim(raw, False) == raw


def test_list_items_are_not_specially_removed():
    completed = "The method is as follows.\n1. Keep one copy.\n2. Save another."
    assert trim(completed+"\n3. Half a sentence", True) == completed
    assert trim(completed+"\n3. Last part", False) == completed+"\n3. Last part"


def test_reviewer_does_not_repeat_a_question():
    previous = ("methods","diffusion","semantic","coord")
    assert sorted(q for batch in REVIEW.values() for q in batch) == list(range(1,13))
    for judge, batch in REVIEW.items():
        for q in batch:
            assert judge != previous[(q-1)//3]
            assert sorted(perm(q)) == sorted(MODES)


def test_frozen_review_covers_all_outputs_without_new_keyed_reads_on_unchanged_text():
    import json
    from research.stop_sentence import score
    rows=json.loads((score.HERE/"results.json").read_bytes())["rows"]
    assert len(rows)==len({(r["question"],r["model"],r["arm"]) for r in rows})==48
    for r in rows:
        a,b=r["before"],r["after"]
        assert b["grade"]==score.rating(r["question"],r["model"],r["arm"])
        assert a["words"]-b["words"]==r["removed_words"]>=0
        assert b["clean"]<=b["worst"]
        if not r["changed"]:
            assert a["clean"]==b["clean"] and a["worst"]==b["worst"]
        else:
            assert r["capped"]
    r=score.analyze(rows)
    assert r["gates"]==dict(ar=True,fast=False,combined=False)
    assert r["groups"]["both-tracks-trim"]["n"]==7
    assert r["groups"]["both-plain-trim"]["n"]==12
    assert r["groups"]["both-both-same"]["identical_grades"]==29
