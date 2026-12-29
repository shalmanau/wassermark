import pytest

from . import code as c
from . import panel
from . import tasks as t
from .trial import LANGS, LEVELS


def test_disjoint_expansion():
    assert t.LEXICON.items() <= panel.LEXICON.items()
    assert {v for k, v in panel.LEXICON.items() if k not in t.LEXICON} == {(2, i) for i in range(4)}
    assert panel.extract("окружностей квадратиком треугольничками звёздочек") == ((), (), tuple(range(4)))
    assert t.extract("окружностей квадратиком треугольничками звёздочек") == ((), (), ())


def test_source_and_edits():
    # Earlier S64 seeds, no inspection of the new panel trial.
    for k, raw in enumerate(LEVELS):
        b = c.Book.demo(64001+k)
        for lang in LANGS:
            text = panel.issue(b, raw, lang)
            assert panel.extract(text) == t.extract(text) == b.write(raw)
            h = next(x for x in panel.find(text) if x.role == 1)
            changed = text[:h.start]+"кружочки"+text[h.end:]
            assert tuple(map(len, panel.extract(changed))) == (16, 15, 17)
            assert b.read(panel.extract(changed)) == raw


def test_repetition_and_invalid():
    same = ((0,)*16, (2,)*16, (3,)*16)
    for lang in LANGS:
        text = panel.render(same, lang)
        assert panel.extract(text) == same
        assert text.count("ещё " if lang == "ru" else "another ") == 12
    with pytest.raises(c.Refusal):
        panel.render(same[:2], "ru")
    with pytest.raises(c.Refusal):
        panel.render(same, "de")
    with pytest.raises(c.Refusal):
        panel.extract("я"*16001)



def test_preserved_panel_results():
    import json
    from pathlib import Path
    from . import panel_trial as pt
    data = Path(__file__).parent / "replay_b"
    for label in ("machine", "manual"):
        expected = json.loads((data / (label+".json")).read_text())
        assert pt.summary(data, label == "manual") == expected
        assert all("wrong" not in row["status"].values() for row in expected["rows"])
    # The archived manual transfer failed the joint gate. Do not silently drop it.
    assert expected["counts"]["panel-extended-all"]["joint"] == 3
