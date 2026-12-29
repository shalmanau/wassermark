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
