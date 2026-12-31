"""Estimate ambivalence of adjacent Russian constituent order (S163)."""

import gzip
import json
import math
import re
from functools import lru_cache

from wassermark.meaning_constructions import _frozen
from wassermark.meaning_editor import local_edit, sentences
from wassermark.meaning_linearize import _complex, _feat, _topology, _windows
from wassermark.meaning_mentions import _protected
from wassermark.meaning_syntax import _TOKEN, _aligned, _load, _spell

_SLOTS = frozenset({"H", "obl", "nsubj", "obj", "iobj", "advmod", "xcomp"})


def windows(t):
    fan, ranges = _topology(t)
    for h, row in _windows(t, fan, ranges):
        if t[h].pos not in ("VERB", "AUX") or _feat(t[h], "VerbForm") not in {"Fin", "Part", "Inf"}:
            continue
        row = _complex(t, row)
        for k, (u, v) in enumerate(zip(row, row[1:])):
            if not {u.role, v.role} <= _SLOTS or max(u.size, v.size) > 8:
                continue
            if any(w.pos in ("PUNCT", "PART", "SCONJ", "CCONJ") for w in t[u.start : v.stop]):
                continue
            yield h, row, k


def features(t, h, row, k):
    verb = t[h]
    a, b = row[k : k + 2]
    htype = _feat(verb, "VerbForm") + ("-pass" if "Voice=Pass" in verb.feats else "")
    prefix = "^" if not a.start else t[a.start - 1].pos
    suffix = t[b.stop].pos if b.stop < len(t) else "$"
    lft = row[k - 1].role if k else "_"
    rgt = row[k + 2].role if k + 2 < len(row) else "_"
    side = "L" if h >= b.stop else "R" if h < a.start else "H"
    context = side + "/" + htype
    left, right = [], []
    for u, out in ((a, left), (b, right)):
        word = t[u.root]
        short = u.role + ":" + word.pos
        detail = u.form + ":" + _feat(word, "Case")
        if u.role == "advmod":
            detail += word.lemma
        size = str(min(u.size, 5))
        typ = short + ":" + size
        spec = detail + ":" + size
        out.extend((u.role, short, detail, typ, spec, word.lemma + ":" + short))
    f = {}

    def add(s, sign):
        f[s] = f.get(s, 0) + sign

    for u, v, lu, lv, sign in ((a, b, left, right, 1), (b, a, right, left, -1)):
        for i, key in enumerate(lu):
            add("x" + str(i) + "/" + key, sign)
            add("s" + side + "/" + key, sign)
            add("p" + key + "/" + lv[i], sign)
            if i < 4:
                add("v" + key + "/" + verb.lemma, sign)
                add("t" + prefix + "/" + key + "/" + suffix, sign)
                add("f" + lft + "/" + key + "/" + rgt, sign)
                add("d" + side + "/" + key + "/" + lv[i], sign)
                add("c" + context + "/" + key, sign)
                add("a" + key + "/" + lv[0], sign)
                add("l" + prefix + "/" + key + "/" + lv[i], sign)
                add("r" + key + "/" + lv[i] + "/" + suffix, sign)
        add("b" + str(min(u.size, 5)) + "/" + str(min(v.size, 5)), sign)
        add("q" + t[u.start].pos + "/" + t[u.stop - 1].pos, sign)
        add("g" + u.form + "/" + v.role + "/" + htype, sign)
        add("m" + str(min(u.size, 5)) + "/" + u.role + "/" + v.role, sign)
        add("h" + u.role + "/" + v.role + "/" + verb.lemma, sign)
    return {i: x for i, x in f.items() if x}


@lru_cache(maxsize=1)
def _load_profile(path):
    return json.loads(gzip.decompress(path.read_bytes()))


_GATE = re.compile(
    r"(?i)^(?:не|ни|ли|же|только|лишь|даже|также|именно|потом|уже|ещ[её]|хотя|прич[её]м|всего|где|что|как|тогда|сначала|пока|более|перв\w*|последн\w*|всегда|почти|вс[её]|всегда|каждый|так|можно|обычно|нигде|прежде|вновь|снова|опять|больше|меньше|особенно|вероятно|сейчас|едва|всегда|ведь)$"
)


def _pairs(t, weights, locked, cut=None):
    n = len(t)
    for h, row, k in windows(t):
        a, b = row[k : k + 2]
        s, m, e = a.start, b.start, b.stop
        if s and t[s - 1].pos in ("PART", "DET", "NUM", "ADP", "ADJ"):
            continue
        if e < n and t[e].pos in ("PART",):
            continue
        if e - s > 10 or locked.intersection(range(s, e)):
            continue
        if any(
            _GATE.fullmatch(z.word) or z.pos in {"SCONJ", "PART"}
            for z in t[max(0, min(s, h) - 1) : max(e, h + 1) + 1]
        ):
            continue
        if not s and t[s].pos in {"NOUN", "PROPN", "ADJ"} and not t[s].named:
            continue
        if t[h].rel in {"acl:relcl", "advcl"}:
            continue
        dist = sum(weights.get(name, 0) * v for name, v in features(t, h, row, k).items())
        score = 1 / (1 + math.exp(abs(dist)))
        if cut is not None:
            if score < cut:
                continue
        elif dist > 0.41 or not _controlled(t, h, a, b):
            continue
        order = tuple([*range(s), *range(m, e), *range(s, m), *range(e, n)])
        yield order, a.role + "-" + b.role, dist


def propose(text, folder, profile, *, pilot=None):
    weights = _load_profile(profile)
    parser = _load("ru", (folder / "parser").resolve())
    blocked, _ = _protected(text)
    for off, s in sentences(text):
        if (
            not 10 <= len(s) <= 1100
            or not re.search("[а-яёА-ЯЁ]", s)
            or re.search(r"[<>/@\\_`]|^[–—-]|[?]", s)
        ):
            continue
        spans = tuple(_TOKEN.finditer(s))
        seq = tuple(m[0] for m in spans)
        if not 4 <= len(seq) <= 100 or (f := _frozen(seq)) is None:
            continue
        t = parser.parse(seq)
        if not t:
            continue
        for order, kind, dist in _pairs(t, weights, f, pilot):
            candidate = _spell(t, spans, order)
            op = local_edit(s, candidate, off, "ordered-" + kind, 1.25 + 0.32 * abs(dist))
            if not op or any(blocked[op.start : op.end]):
                continue
            u = parser.parse(tuple(_TOKEN.findall(candidate)))
            if u and _aligned(t, u, order):
                yield op, dist


def _controlled(t, h, a, b):
    s, m, e = a.start, b.start, b.stop
    predicate = t[h]
    if not s or t[s - 1].word in ("—", "–", "-", ":") or e - s > 8:
        return False
    if e < len(t) and t[e].word in ("—", "–", "-", ":", "»", "("):
        return False
    if t[s - 1].word == "," and predicate.rel not in ("conj", "ccomp"):
        return False
    if any(
        n.rel in {"flat:name", "appos", "nummod", "conj", "fixed", "flat:foreign", "acl", "nmod"}
        or n.word[0].isupper()
        for i, n in enumerate(t[s:e], s)
        if i != h
    ):
        return False
    if any(x.pos == "PROPN" for x in t[s:e]):
        return False
    if not (
        ("VerbForm=Fin" in predicate.feats or "Variant=Short" in predicate.feats)
        or ("VerbForm=Inf" in predicate.feats and predicate.rel == "xcomp")
    ):
        return False
    roles = {a.role, b.role}
    if "H" in roles:
        u = b if a.role == "H" else a
        target = t[u.root]
        if u.role in {"obj", "iobj"}:
            return (
                u.size == 1
                and target.pos == "PRON"
                and target.word.lower()
                in {
                    "его",
                    "их",
                    "ее",
                    "её",
                    "ей",
                    "ему",
                    "им",
                    "мне",
                    "меня",
                    "нас",
                    "нам",
                    "вас",
                    "вам",
                }
                and not (b.role != "H" and t[s - 1].pos in ("VERB", "AUX"))
            )
        if u.role == "obl":
            if t[u.start].pos != "ADP" or target.pos not in ("PRON", "NOUN") or u.size > 4:
                return False
            if target.pos == "PRON" and t[u.start].word.lower() not in (
                "с",
                "к",
                "для",
                "ему",
                "о",
            ):
                return False
            if t[u.start].word.lower() not in (
                "в",
                "во",
                "при",
                "вне",
                "на",
                "из",
                "для",
                "с",
                "к",
                "по",
                "о",
                "после",
                "до",
                "через",
                "за",
                "перед",
            ):
                return False
            subject = any(
                n.head == h and n.rel.startswith("nsubj") and i < s for i, n in enumerate(t)
            )
            if a.role == "H":
                return (
                    subject
                    and e < len(t)
                    and t[e].pos not in ("PUNCT", "SCONJ", "CCONJ", "VERB")
                    and t[e].head == h
                )
            return subject and (e == len(t) or t[e].pos in ("PUNCT", "CCONJ", "ADP", "SCONJ"))
        if u.role == "advmod":
            return (
                u.size == 1
                and a.role == "H"
                and target.pos == "ADV"
                and not target.word.endswith("же")
                and t[s - 1].pos not in ("VERB", "AUX")
            )
    if roles == {"obl", "obl"}:
        return (
            t[s].pos == t[m].pos == "ADP"
            and t[s].word != t[m].word
            and s == h + 1
            and (e == len(t) or t[e].pos == "PUNCT")
            and t[a.root].pos == t[b.root].pos == "NOUN"
        )
    if roles == {"obj", "obl"} and s == h + 1 and (e >= len(t) or t[e].pos == "PUNCT"):
        return t[a.root].pos == t[b.root].pos == "NOUN" and (
            (b.role == "obl" and a.size > b.size) or (a.role == "obl" and b.size < a.size)
        )
    return False
