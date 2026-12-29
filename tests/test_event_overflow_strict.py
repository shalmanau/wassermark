import pytest

from research.event_overflow import strict as s, check_plus
from wassermark import event_extra as lex, event_code as ec


@pytest.fixture(scope="module")
def reader():
    return s.OverflowReader(None, s.ExerciseKey.demo(637511))


def test_unordered_preemption_and_budget():
    assert s.lattice()["actual_max"] == 31248
    assert s.clean_exact()["h"] == 949
    assert set(s.demonstration()) == {"en", "ru"}


@pytest.mark.parametrize("data", [None, b"\x00", b"\x00\x00", b"\x00a"])
def test_strict_correct_and_conflict(reader, data):
    x = reader.events.encode(data)
    other = reader.events.encode(b"\xff")
    for lang in ("en", "ru"):
        decision = s.strict(reader, lex.render(x*2, lang))
        assert decision.reason == "extra" and decision.result.detected
        assert decision.result.bits == len(data or b"")*8
        assert decision.result.value == (int.from_bytes(data, "big") if data else None)
        assert s.strict(reader, lex.render(x+other, lang)).reason == "two-orders"


def test_retain_observed_legacy_numbers(reader):
    text = lex.render(reader.events.encode(b"\x00q\x01\x02"))
    assert s.strict(reader, text).result == s.Old.evaluate(reader, text).decide()
    assert s.strict(reader, text).reason == "previous"


def test_refuse_shapes_and_incompatible_observations(reader):
    assert s.strict(reader, "Hello.").reason == "unsupported-form"
    for n, m, injection, u, v in check_plus.COLLISIONS:
        x = reader.events.encode(ec.extract_bytes(u), n=n)
        y = reader.events.encode(ec.extract_bytes(v), n=m)
        extra = tuple(row for i, row in enumerate(y) if i not in injection)
        obs = x + extra[:2] + tuple((a, b, None) for a, b, _ in extra[2:])
        text = lex.render(obs)
        assert lex.extract(text) == obs
        assert s.strict(reader, text, plus=True).reason == "incompatible-length"
    x = reader.events.encode(bytes(8))
    assert s.strict(reader, lex.render(x + x[:3]), plus=True).reason == "no-event-route"


@pytest.mark.parametrize("n", range(2, 8))
def test_legacy_sizes_on_safe_shapes(reader, n):
    from research.event_overflow.plus import length
    x = reader.events.encode(bytes(n))
    obs = x + x[:length(n)]
    text = lex.render(obs)
    decision = s.strict(reader, text, plus=True)
    assert decision.result.detected and decision.result.bits == n*8
    assert decision.result.value == 0
