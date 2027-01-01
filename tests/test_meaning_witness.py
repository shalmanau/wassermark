"""Competitor routing and numerical lower bounds in the actual automatic reader."""

from random import Random

from wassermark.meaning_channel import (
    CHECKS,
    GROUP_BITS,
    Protected,
    admissible,
    recover,
    Found,
)
from wassermark.meaning_text import Edit, _pieces
from wassermark.meaning_witness import rivals, certify
from wassermark.meaning_transport import write


def test_competing_groups_against_naive_search():
    rng = Random(204)
    vocabulary = (
        "теперь еще и прежде вместо снова в есть довольно ранее света как на".split()
    )
    unsafe = 0
    for _ in range(60):
        k = rng.randrange(15, 35)
        p = _pieces(". ".join(" ".join(rng.choices(vocabulary, k=4)) for i in range(k)))
        pr = Protected(p)
        init = pr.value()
        guard = CHECKS["P"]
        rival = set()
        for i in range(k):
            for d in range(1, 1 << GROUP_BITS):
                x = pr.layer.locate(init ^ pr.layer.column(i, d))
                if x:
                    data, tag = divmod(x[0] >> pr.layer.r, 1 << guard)
                    if tag == 0 and admissible(data, k, guard):
                        rival.add(i)
        assert rivals(p) == frozenset(rival)
        unsafe += len(rival)
    assert unsafe > 0


def test_end_to_end_survival_bound():
    # A real blind N packet. Occurrences, not distinct forms, determine
    # replacement probabilities. Test the fast count against the real reader.
    text = ""
    bank = []
    for i in range(55):
        text += f"План {i} "
        j = len(text)
        text += "позже обновят. "
        bank.append(Edit(j, j + 5, "позднее", cost=1))
    q = write(text, "да", bank, modes=("N",), compatibility=False)
    assert q and recover(q.text) == Found("да", "N")
    result = certify(q.text)
    p = _pieces(q.text)
    assert result and result.deletions == 165
    assert 0 < result.replace <= 1
    assert 0 < result.delete <= 1
    alphabet = [w for w in p.tokens if w.isalpha()]
    assert result.substitutions == sum(w != y for w in alphabet for y in alphabet)
    assert result.same_substitutions <= result.substitutions
    assert result.same_deletions <= result.deletions
    # Compute exact deletion success on all positions by invoking all modes.
    ok = 0
    for j, w in enumerate(p.tokens):
        if not w.isalpha():
            continue
        txt = q.text[: p.starts[j]] + q.text[p.ends[j] :]
        got = recover(txt)
        ok += isinstance(got, Found) and got.message == "да"
    assert result.same_deletions <= ok


def test_inapplicable():
    assert certify("") is None
