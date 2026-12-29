"""S23c+ integration of the public app vocabulary with the automatic reader."""
import itertools

import pytest

from wassermark import event_extra as ext, event_text as base
from wassermark.event_code import EventKey


def test_all_legacy_ids_and_every_normalized_form():
    assert base.aliases().items() <= ext.aliases().items()
    assert len(base.aliases()) == 4521
    assert len(ext.aliases()) == 5178
    for role, records in enumerate(ext.vocabulary()):
        assert records[:161] == base.vocabulary()[role]
        assert len(records) == ext.Q == 187
        for index, record in enumerate(records):
            row = tuple(index if i == role else None for i in range(3))
            for alias in record["aliases"]:
                assert ext.extract(alias.upper()) == (row,)
            for key in ("en", "ru", "form"):
                assert ext.extract(record[key]) == (row,)


def test_controlled_render_and_nonstandard_word_order():
    for index in range(ext.Q):
        pair = ((index, (index+10) % ext.Q, (index+37) % ext.Q),
                ((index+1) % ext.Q, (index+11) % ext.Q, (index+38) % ext.Q))
        for lang in ("en", "ru"):
            assert ext.extract(ext.render(pair, lang)) == pair
    assert ext.extract("Лиаму из Дубая доставили холодильники.") == ((161, 161, 161),)
    assert ext.extract("A refrigerator was ordered by Liam in Dubai.") == ((161, 161, 161),)
    assert ext.extract("Стульями пользовались в Хиросиме.") == ((None, 177, 164),)


def test_pipeline_distinguishes_marker_from_zero_bytes_under_losses():
    channel = base.EventText(EventKey.demo(583147, q=ext.Q), version="plus")
    for data in (None, b"\x00", b"\x00\x00"):
        original = channel.encode(data)
        for lang in ("en", "ru"):
            assert ext.extract(channel.write(data, lang=lang)) == original
        # A conflicting substitution repeats an ID already present in the other row.
        for erase, replace in itertools.permutations(range(6), 2):
            values = list(sum(original, ()))
            values[replace] = values[(replace+3) % 6]
            values[erase] = None
            changed = (values[3:], values[:3])
            result = channel.detect(ext.render(changed, "ru"))
            assert result.detected and result.data == data
            assert result.reason == ("presence" if data is None else "payload")
            assert result.bits == 8*len(data or b"")
            assert result.p < .001


def test_collisions_of_new_forms_are_rejected():
    record = dict(en="Example", ru="Пример", form="Пример",
                  aliases=["example", "пример", "minsk"])
    with pytest.raises(ValueError, match="Ambiguous"):
        ext._extend([[record], [], []])
    with pytest.raises(ValueError):
        base.EventText(EventKey.demo(87931), version="plus")
