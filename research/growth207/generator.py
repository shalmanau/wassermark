"""Conservative corpus-conditioned additions to a prepared native bank."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from wassermark.meaning_constructions import _feat, _frozen
from wassermark.meaning_flex import _agrees
from wassermark.meaning_linearize import _topology
from wassermark.meaning_syntax import _load, _same_tree, parse_session
from wassermark.meaning_text import Edit

from . import fourth, grammar, order, pilot, verbs
from .novel import novel


@dataclass(frozen=True)
class Models:
    slots: dict
    orders: dict
    verbs: dict
    timing: dict

    @classmethod
    def load(cls, folder):
        return cls(*(pilot.load(Path(folder) / (name + ".json.gz"))
                     for name in ("model", "orders", "verbs", "timing")))


_PERSONAL = {"он", "она", "они"}
_LOCATIVE = {"в", "во", "на"}
_STATIC = {"находиться", "располагаться", "размещаться"}
_INQUIRY = {
    "знать", "спросить", "спрашивать", "думать", "уточнить", "узнать",
    "понять", "выяснить", "решить", "помнить", "установить", "рассказать",
}
_TENSE = {"затем", "позже", "позднее", "впоследствии"}


def echo(text, e):
    """Do not introduce a repeated stock phrase within about two sentences."""
    pattern = r"\b" + re.escape(e.text) + r"\b"
    return bool(
        re.search(pattern, text[max(0, e.start - 205) : e.start], re.I)
        or re.search(pattern, text[e.end : e.end + 205], re.I)
    )


def sequential(t, w, slot):
    i, j = slot.start, slot.end
    h = t[j - 1].head
    if h < j or h > j + 4 or t[h].rel not in ("conj", "parataxis"):
        return False
    prev = t[h].head
    if not 0 <= prev < i or t[prev].rel not in ("root", "conj", "parataxis"):
        return False
    if any(z.lemma in _INQUIRY for z in t[max(i - 6, 0) : i]):
        return False
    if not grammar.finite(t[prev]) or not grammar.finite(t[h]):
        return False
    if any(z.pos == "PART" and z.head in (prev, h) for z in t):
        return False
    if any(z.rel in ("acl:relcl", "ccomp", "xcomp") for z in t[prev + 1 : i]):
        return False
    if _feat(t[prev], "Tense") != _feat(t[h], "Tense"):
        return False
    # In a relative adverbial clause the second subject may be understood.
    # Do not lose the coordinator and create an ambiguous asyndeton.
    return slot.output != "затем" and w.count("чего") + w.count("затем") == 1


def mobile(t, w, slot, parser):
    i, j = slot.start, slot.end
    if slot.group != "mobile-dat" or j - i != 2 or not i:
        return False
    if t[i].pos == "VERB" and t[i - 1].lemma != "который":
        return False
    if t[i].pos == "PRON" and t[j].pos not in ("ADP", "NOUN", "ADJ", "PUNCT"):
        return False
    v = i if t[i].pos == "VERB" else j - 1
    if t[v].rel not in ("root", "acl:relcl") or w[j] == ",":
        return False
    if min(slot.right) < 3:
        return False
    indices = (*range(i), i + 1, i, *range(j, len(t)))
    return _same_tree(t, parser.parse(tuple(t[k].word for k in indices)), indices)


def allow_slot(t, w, slot, models, parser):
    i, j = slot.start, slot.end
    a = " ".join(w[i:j])
    b = slot.output
    g = slot.group
    if g in ("drop-aux", "add-aux"):
        return fourth.historical(t, w, slot, models.timing) in ("year", "day")
    if not grammar.filter_slot(t, w, slot, models.slots):
        return False
    if g.startswith("mobile-"):
        return mobile(t, w, slot, parser)
    if g == "sequence_clause":
        return sequential(t, w, slot)
    if g == "sequence":
        return (
            b != "потом" and t[j - 1].head >= j and grammar.finite(t[t[j - 1].head])
            and (not i or t[i - 1].pos == "CCONJ")
        )
    if g == "relative":
        return not any(z.lemma == "который" for z in t) and not verbs._rivals(t, i - 2)
    if g == "later":
        h = t[j - 1].head
        return (
            h >= j and t[h].rel in ("root", "conj", "parataxis")
            and b in _TENSE and (a in _TENSE or "Aspect=Perf" in t[h].feats)
            and (not i or w[i - 1] in (",", ";", "но", "а", "и"))
            and not set(w[j : j + 2]) & {"чем", "этого", "того", "же", "лишь"}
            and w[j] not in ("всех", "всего") and not w[j].isdecimal()
            and _feat(t[j], "Case") != "Gen"
        )
    if g == "during":
        return (
            b != "в период" and (not i or t[i - 1].pos != "PART")
            and not set(w[j : j + 6]) & {"период", "время", "ход"}
        )
    if g == "among":
        return (
            b == "в числе" and (not i or w[i - 1] == ",") and "были" in w[j : j + 6]
            and not set(w[j : j + 10]) & {"число", "количество", "много", "множество"}
        )
    if g == "located":
        return (
            t[i].rel == "root" and _feat(t[i], "Number") == "Sing"
            and not any(z.head == i and z.rel.startswith(("cop", "aux")) for z in t)
        )
    if g in ("contrast", "again"):
        return not set(w[:i]) & {"не", "только", "ни"} and min(slot.right) >= 3
    if g in ("take0", "take1", "take2"):
        return t[i].rel == "root" and not set(w) & grammar._FOCUS
    if g == "including":
        return not i and slot.common >= 5
    return False


def date_or_number(t, i):
    z = t[i]
    if z.pos == "NUM" and z.word.isdecimal():
        return True
    if z.pos == "ADP" and z.word.lower() in _LOCATIVE and i + 1 < len(t):
        return t[i + 1].word.isdecimal() or t[i + 1].pos == "PROPN"
    return False


def allow_move(t, w, fan, move):
    """Use a pre-existing grammatical anchor on both sides of the movement."""
    h, a, b = move.v, move.start, move.stop
    if min(move.fine) < 3 or t[h].rel != "root":
        return False
    if any(t[k].rel in ("mark", "parataxis", "advcl", "ccomp") for k in fan[h]):
        return False
    subjects = [k for k in fan[h] if t[k].rel.startswith("nsubj")]
    if len(subjects) != 1 or not _agrees(t, fan, h, subjects[0]):
        return False
    k = subjects[0]
    if k > h or b - a > 4 or t[h].lemma in ("быть", "иметь", "мочь", "должен"):
        return False
    if any(x.lemma in ("свой", "сам", "тот") for x in t[a:b]):
        return False
    personal = w[k] in _PERSONAL
    if move.kind == "ASV-SVA":
        return (
            a == 0 and personal and w[a] in ("здесь", "там")
            and h + 1 < len(t) and t[h + 1].pos not in ("CCONJ", "PUNCT")
        )
    if move.kind not in ("PS-SP", "PSV-SVP", "PSVO-SVOP", "SVP-PSV", "SVPP-PSVP"):
        return False
    target = t[a].head
    if not a < target < b or t[target].pos not in ("NOUN", "PROPN"):
        return False
    loc = w[a] in _LOCATIVE and _feat(t[target], "Case") == "Loc"
    date = any(z.lemma in grammar._MONTH or z.lemma == "год" for z in t[a:b])
    if a == 0:
        if not personal or k != b or not (loc or date or w[a] == "после"):
            return False
        if move.kind == "PS-SP":
            return b - a <= 2 or date
        if move.kind == "PSV-SVP":
            return h + 1 < len(t) and date_or_number(t, h + 1)
        return move.kind == "PSVO-SVOP" and not any(
            t[p].rel == "conj" for p in fan[h]
        )
    if move.order[0] != a or b >= len(t) or not (loc or date):
        return False
    if any(z.pos == "CCONJ" for z in t[b : b + 10]):
        return False
    if move.kind == "SVPP-PSVP" and not (personal and t[target].pos == "PROPN"):
        return False
    # Refuse the new ending "На турнире она выступала." Leave another
    # argument in place to bear the natural focus instead.
    return (
        date_or_number(t, b)
        or (personal and w[b : b + 2] == ("в", "течение"))
    )


def variants(text, folder, models):
    parser = _load("ru", (Path(folder) / "parser").resolve())
    for off, s, ms, t in pilot.sources(text, folder, parser):
        if not s.endswith(".") or s[0] in "—–-":
            continue
        locked = _frozen(tuple(n.word for n in t))
        if locked is None:
            continue
        w = tuple(z.word.lower() for z in t)
        for slot in pilot.candidates(t, models.slots):
            if locked.intersection(range(slot.start, slot.end)):
                continue
            if not allow_slot(t, w, slot, models, parser):
                continue
            e = pilot.emit(text, off, ms, slot)
            if not echo(text, e):
                yield e
        fan, _ = _topology(t)
        for move in order.proposals(t, ms, off, models.orders):
            if allow_move(t, w, fan, move) and order.matches(t, ms, off, move, parser):
                yield move.edit
        for move in fourth.rotations(t, ms, off, models.orders):
            if t[move.v].lemma not in _STATIC or w[move.start] not in ("в", "за", "на", "во"):
                continue
            if order.matches(t, ms, off, move, parser):
                yield move.edit
        for v in verbs.forms(t):
            if locked.intersection(range(v.start - 2, v.end)):
                continue
            if verbs._norm(t[v.head].lemma) not in models.verbs or not verbs.paired(t, v, parser):
                continue
            a = off + ms[v.start].start()
            b = off + ms[v.end - 1].end()
            yield Edit(a, b, " ".join(v.tokens), 1.25, "growth-" + v.kind)


def additions(text, bank, folder, models):
    with parse_session():
        return list(novel(text, bank, variants(text, folder, models)))
