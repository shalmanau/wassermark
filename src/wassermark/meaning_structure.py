"""Russian alternatives licensed by a complete local predicate frame."""

from __future__ import annotations

from pathlib import Path
import re

from .meaning_constructions import _children, _feat, _frozen, _role
from .meaning_editor import sentences
from .meaning_flex import _calendar, _slot
from .meaning_forms import _dated_passive, _salient_time
from .meaning_linearize import _topology
from .meaning_mentions import _protected
from .meaning_syntax import _TOKEN, _load, _morphology, _same_tree
from .meaning_text import Edit, words


_CUE = re.compile(r"\b(?:[12]\d{3}|сво\w+|потом|затем|его|е[её]|их|ему|ей|им)\b", re.I)
_MARKUP = re.compile(r"[<>/@\\_`]|^[–—-]")
_SCOPE = frozenset(
    "не нет ни даже только лишь всего тоже всё все же если как хотя именно ведь уже ещё еще также бы якобы разве опять снова сам сама сами само".split()
)
_CONTROL = frozenset(
    "мочь смочь уметь суметь хотеть пытаться решить начать перестать продолжать продолжить стать стремиться".split()
)
_CULTURE = frozenset(
    "наука история развитие исследование культура искусство изучение создание победа".split()
)
_PHASE = frozenset(
    "начать начинать продолжить продолжать завершить завершать закончить заканчивать прекратить прекращать".split()
)


def _personal(parser, t, w, fan):
    """Postpose an unstressed object if reparsing preserves the entire sentence."""
    for i in range(1, len(t) - 2):
        p, v, left = t[i], t[i + 1], t[i - 1]
        if (
            w[i] not in {"его", "её", "ее", "их", "ему", "ей", "им"}
            or p.pos != "PRON"
            or p.head != i + 1
            or fan[i]
            or p.rel not in {"obj", "iobj"}
            or _feat(p, "Case") not in {"Acc", "Dat"}
            or "Person=3" not in p.feats
            or v.pos != "VERB"
            or not v.word.islower()
            or not p.word.islower()
            or w.count(w[i]) > 1
            or w[i - 1] in _SCOPE
            or w[i + 2] in _SCOPE
            or any(t[k].pos == "PART" for k in fan[i + 1])
        ):
            continue
        if w[i] in {"его", "её", "ее", "их"} and (
            p.rel != "obj" or left.pos == "NOUN" or t[i + 2].pos not in {"ADP", "PUNCT", "ADV"}
        ):
            continue
        if "VerbForm=Fin" in v.feats and "Mood=Ind" in v.feats:
            if left.head != i + 1 or left.rel != "nsubj" or "Case=Nom" not in left.feats:
                continue
        elif "VerbForm=Inf" in v.feats and v.rel == "xcomp":
            # «позволяет ей уйти» and «заставляет её уйти» have another controller.
            if (
                v.head != i - 1
                or left.lemma not in _CONTROL
                or "VerbForm=Fin" not in left.feats
                or "Case=Acc" not in p.feats
                or any(t[k].pos == "PART" for k in fan[i - 1])
                or not any(
                    a.is_known and a.tag.POS == "INFN" and a.tag.transitivity == "tran"
                    for a in _morphology().parse(v.word)
                )
            ):
                continue
        else:
            continue
        order = _slot(t, i, i + 1, i + 2)
        revised = tuple(t[j].word for j in order)
        if _same_tree(t, parser.parse(revised), order):
            yield i, i + 2, v.word + " " + p.word, "personal", 1.33


def _chain(t, w, fan):
    """Keep an overt temporal marker, including with an elliptical second verb."""
    root = next((i for i, n in enumerate(t) if n.rel == "root" and n.pos == "VERB"), None)
    if root is None or any(t[i].pos == "PART" for i in fan[root]):
        return
    for i in range(root + 2, len(t) - 1):
        if (
            w[i] not in {"затем", "потом"}
            or w[i - 1] != ","
            or not w[i - 2].isalnum()
            or w[i + 1] in _SCOPE
            or "а" in w[max(0, i - 8) : i]
            or w.count("затем") + w.count("потом") > 1
        ):
            continue
        if (
            t[i].pos == "ADV"
            and t[i].head > i
            and w[i + 1] not in {"чтобы", "ли", "или", "и", ",", "—"}
        ):
            yield i, i + 1, "а " + w[i], "sequence", 1.05


def _possessive(t, w, fan):
    """Remove redundant reflexive marking in fixed verb–object combinations."""
    for i, h in enumerate(t[:-2]):
        d, o = t[i + 1 : i + 3]
        if (
            h.pos != "VERB"
            or "VerbForm=Fin" not in h.feats
            or d.lemma != "свой"
            or d.rel != "det"
            or d.head != i + 2
            or fan[i + 1]
            or o.head != i
            or o.rel != "obj"
            or "Case=Acc" not in o.feats
            or any(t[z].pos == "PART" for z in fan[i])
            or _children(t, i + 2, "conj")
        ):
            continue
        phase = (
            h.lemma in _PHASE
            and o.lemma in {"карьера", "деятельность", "существование"}
            and not _children(t, i + 2, "nmod")
        )
        contribution = (
            h.lemma in {"внести", "вносить"}
            and o.lemma == "вклад"
            and i + 4 < len(w)
            and w[i + 3] == "в"
            and t[i + 3].head == i + 4
            and t[i + 4].head == i + 2
            and t[i + 4].lemma in _CULTURE
        )
        if phase or contribution:
            yield i, i + 3, h.word + " " + o.word, "possessive-short", 1.02


def _anchored(t, w, k, start):
    """Require a completed, explicit calendar year modifying this predicate."""
    for j in range(max(0, k - 12), min(len(t), k + 10)):
        if not (w[j] in {"в", "во", "весной", "летом", "осенью", "зимой"} or w[j].isdecimal()):
            continue
        if j and (t[j - 1].pos == "ADP" or w[j - 1] in _SCOPE or w[j - 1] in {"–", "—", "-"}):
            continue
        match = _calendar(t, j)
        if not match or match[1] != "date":
            continue
        date = t[j : match[0]]
        if not any(
            n.word.isdecimal() and len(n.word) == 4 and 1000 <= int(n.word) < 2026 for n in date
        ):
            continue
        if not any(n.head == k and n.rel in {"obl", "nummod"} for n in date):
            continue
        gap = t[min(match[0], k + 1) : max(j, start)]
        if not any(n.pos in {"VERB", "PART", "PUNCT", "SCONJ", "CCONJ"} for n in gap):
            return True
    return False


def _dated(t, w, fan):
    """Supply or omit agreeing past быть in a dated perfective passive."""
    for k, p in enumerate(t):
        if (
            p.pos != "VERB"
            or not p.word.islower()
            or p.rel not in {"root", "conj"}
            or not all(f in p.feats for f in ("Variant=Short", "Voice=Pass", "Aspect=Perf"))
        ):
            continue
        # Explicit opening hours can describe a recurring state.
        if p.lemma in {"закрыть", "открыть"} and any(
            x in w for x in ("по", "до", "для", "с", "со", "каждый", "ежедневно")
        ):
            continue
        aux = [i for i in fan[k] if _role(t[i]) in {"aux", "cop"} or t[i].pos == "AUX"]
        if aux and aux != [k - 1]:
            continue
        start = k - int(bool(aux))
        if (
            not start
            or t[start - 1].pos in {"VERB", "AUX", "PUNCT", "CCONJ"}
            or w[start - 1] in _SCOPE
            or any(
                t[i].pos == "PART"
                or t[i].lemma in _SCOPE
                or t[i].lemma in {"куда", "откуда", "где", "когда", "который"}
                or t[i].rel in {"advcl", "ccomp", "xcomp"}
                for i in fan[k]
            )
            or any(t[i].rel == "conj" and not _children(t, i, "nsubj") for i in fan[k])
            or not _anchored(t, w, k, start)
        ):
            continue
        tags = {
            "были"
            if a.tag.number == "plur"
            else {"masc": "был", "femn": "была", "neut": "было"}.get(a.tag.gender)
            for a in _morphology().parse(p.word)
            if a.is_known
            and a.tag.POS == "PRTS"
            and a.tag.aspect == "perf"
            and a.tag.tense == "past"
        }
        if len(tags) != 1 or not (helper := tags.pop()) or (aux and w[k - 1] != helper):
            continue
        yield start, k + 1, p.word if aux else helper + " " + p.word, "dated", 1.4


def edits(text: str, folder: Path) -> list[Edit]:
    """Return original Unicode spans, respecting quote and repetition limits."""
    if not _CUE.search(text) or not re.search("[а-яё]", text, re.I):
        return []
    parser = _load("ru", (Path(folder) / "parser").resolve())
    hidden, _ = _protected(text)
    result = []
    reserved = {"copula": [], "elliptic": [], "sequence": []}
    for off, s in sentences(text):
        if len(s) > 1350 or _MARKUP.search(s) or s.endswith("?") or not _CUE.search(s):
            continue
        matches = tuple(_TOKEN.finditer(s))
        if not 4 <= len(matches) <= 110:
            continue
        seq = tuple(m[0] for m in matches)
        locked = _frozen(seq)
        if locked is None or not (t := parser.parse(seq)):
            continue
        fan, _ = _topology(t)
        w = tuple(n.word.casefold() for n in t)
        # Do not revive alternatives suppressed by the frequency cap in forms.
        for rule in _dated_passive(t, w):
            reserved[rule.kind].append(off + matches[rule.a].start())
        for rule in _salient_time(t, w):
            if rule.kind == "sequence":
                reserved[rule.kind].append(off + matches[rule.a].start())
        rules = (
            _personal(parser, t, w, fan),
            _dated(t, w, fan),
            _chain(t, w, fan),
            _possessive(t, w, fan),
        )
        for family in rules:
            for a, b, value, kind, cost in family:
                left, right = off + matches[a].start(), off + matches[b - 1].end()
                if (
                    locked.intersection(range(a, b))
                    or any(hidden[left:right])
                    or text[left:right] != " ".join(seq[a:b])
                    or words(text[left:right]) == words(value)
                ):
                    continue
                if (
                    kind == "sequence"
                    and value in text[max(0, left - 710) : right + 710].casefold()
                ):
                    continue
                result.append(Edit(left, right, value, cost, "structure-" + kind))
    chosen = []
    for e in result:
        if e.kind in {"structure-dated", "structure-sequence"}:
            form = (
                "sequence"
                if e.kind == "structure-sequence"
                else "copula"
                if " " in e.text
                else "elliptic"
            )
            gap = {"copula": 120, "elliptic": 650, "sequence": 710}[form]
            if any(abs(x - e.start) < gap for x in reserved[form]):
                continue
            reserved[form].append(e.start)
        chosen.append(e)
    return chosen
