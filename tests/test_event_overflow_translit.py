"""S41 public-transcription checks. Optional reproduction dependency."""
import json
import pytest

pytest.importorskip("text_unidecode")

from research.event_overflow.translit import normalize, _tables, recover
from research.event_overflow.translit_eval import archive, split, sign_test, JOINT
from research.event_overflow.study import HERE
from wassermark import event_extra as lex


@pytest.mark.parametrize("before,after", [
    ("Alisa from Varshava", "Alice from Warsaw"),
    ("Alisa из Varshava", "Алиса из Варшавы"),
    ("Alisa   FROM\tKrakov", "Alice   FROM\tKrakow"),
    ("Alisa from Varshava. Alisa из Krakov.", "Alice from Warsaw. Алиса из Кракова."),
    ("Alisa from Unknown", "Alice from Unknown"),
    ("Alisa orders Varshava", "Alisa orders Varshava"),
    ("Alisa from\nVarshava", "Alisa from\nVarshava"),
    ("Alisa-from-Varshava", "Alisa-from-Varshava"),
    ("x-Alisa from Varshava", "x-Alisa from Varshava"),
    ("Alisa from Varshava's", "Alisa from Varshava's"),
    ("Varshava from Alisa", "Varshava from Alisa"),
])
def test_local_role_boundaries(before, after):
    assert normalize(before) == after
    assert normalize(after) == after


def test_retain_entire_public_dictionary_and_skip_ambiguity():
    for form in lex.aliases():
        for role in (0,1):
            assert recover(form,role,"en") == form
    for role, table in enumerate(_tables()):
        for value, ids in table.items():
            if len(ids)>1:
                assert recover(value,role,"en") == value


def test_frozen_split_and_pair_unit():
    outputs, _ = archive()
    previous = json.loads((HERE/"translit_results.json").read_bytes())
    grouped = split(previous["records"])
    assert sorted(x["id"] for x in grouped["main"] + grouped["blind"]) == [
        i for i in sorted(outputs) if i not in (140,141)]
    assert sum(r["marked"] for r in grouped["main"]) == 94
    result = sign_test(grouped["main"],.001,JOINT)
    assert result == previous["summary"]["main"]["both"]["levels"]["0.001"][JOINT]
    assert (result["tasks"],result["gain"],result["loss"],result["p"]) == (60,2,0,.5)
    assert previous["passed"] is False
