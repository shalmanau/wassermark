"""One-sided lexical variation, permutation resolution and four full data bytes."""

import re
from random import Random

import pytest

from wassermark.meaning_bag import read
from wassermark.meaning_boundary import columns
from wassermark.meaning_junction import TYPES, Junction, frame, pair, parse, symbol
from wassermark.meaning_select import select
from wassermark.meaning_text import Edit, _pieces, apply


def test_context_changes_which_words_are_observed():
    assert len(TYPES) == 1485
    assert symbol("петрушка") == symbol("морковь")
    assert pair("петрушка", "лежит") == pair("морковь", "лежит")
    assert pair("петрушка", "и") != pair("морковь", "и")
    words = "Красные помидоры и огурцы лежат на столе."
    swapped = words.replace("помидоры и огурцы", "огурцы и помидоры")
    assert Junction(_pieces(words)).value() != Junction(_pieces(swapped)).value()


@pytest.mark.parametrize(
    "message",
    ["да", "ef1132a0", "00000000", "ffffffff", "FE501e37", "0011FEAB", "test", "dQ4!", "Ъ!", "€!"],
)
def test_framing_whole_message_with_noise_above_the_frame(message):
    v, n = frame(message)
    assert parse(v | Random(n).getrandbits(200) << n) == message
    assert parse(v ^ 1) is None


def test_results_in_an_unrelated_sentence_do_not_require_the_original():
    source = " ".join(f"В книге упомянуты огурцы и помидоры под номером {i}." for i in range(86))
    bank = [Edit(*m.span(), "помидоры и огурцы") for m in re.finditer("огурцы и помидоры", source)]
    p = Junction(_pieces(source))
    msg = "9ed06ba4"
    value, width = frame(msg)
    items, options = columns(p, bank, width)
    picks = select(items, (p.value() ^ value) & ((1 << width) - 1), width)
    assert picks
    doc = apply(source, [options[x] for x in picks])
    for result in [doc, doc.upper(), doc.replace("книге", "тетради", 1)]:
        assert read(result).message == msg
        assert read(result).method == "J"


def test_new_header_is_not_read_as_raw_data_in_a_very_short_text():
    from wassermark.meaning_junction import eligible

    assert not eligible(527, 44)
    assert eligible(528, 44)
    p = Junction(_pieces("Слово " * 527))
    p.value = lambda: frame("1234abcf")[0]
    assert p.read() is None
