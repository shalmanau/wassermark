"""Experimental, writer-only Russian phrase proposals (S103).

Profiles are estimated offline from training text. The reader has no dependency
on this file, the profile, or the parser. See research/meaning_phrases/.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import os
import re

from .meaning_constructions import _anchors, _frozen, _hazard, _outside, construction_edits
from .meaning_span import _BLOCKED
from .meaning_syntax import SyntaxEdit, _Node, _SCOPE, _TOKEN, _Tree, _load, _morphology

_VERSION = 1
_RUSSIAN = re.compile(r"[а-яё]+(?:-[а-яё]+)*")
_NUMBER = re.compile(r"[0-9]+(?:[.,:-][0-9]+)*")
_NAMES = frozenset({"Name", "Patr", "Surn", "Geox", "Orgn", "Trad", "Abbr", "Init"})


def _norm(word: str) -> str:
    return word.casefold().replace("ё", "е")


def _make_index(forms):
    """Match complete token sequences without a hand-built substitution table."""
    lookup = defaultdict(list)
    for i, phrase in enumerate(forms):
        words = tuple(phrase.split())
        lookup[words[0]].append((words, i))
    return dict(lookup)


def _hits(words, lookup):
    for i, word in enumerate(words):
        for phrase, key in lookup.get(word, ()):
            if len(phrase) == 1 or words[i:i+len(phrase)] == phrase:
                yield i, i+len(phrase), key


@lru_cache(maxsize=120000)
def _features(word: str) -> tuple[str, str]:
    """A coarse slot type and a lexical lemma used only for adjacent context."""
    if not _RUSSIAN.fullmatch(word):
        if _NUMBER.fullmatch(word):
            return "#", "#"
        return "X", "X"
    parsed = _morphology().parse(word)[0]
    tag = parsed.tag
    if not parsed.is_known or not tag.POS:
        return "UNKN", "UNKN"
    if _NAMES & tag.grammemes:
        return "NAME", "NAME"
    case = "." + tag.case if tag.case else ""
    return tag.POS + case, _norm(parsed.normal_form)


def _near(words: tuple[str, ...], i: int, step: int) -> tuple[str, str, str]:
    if not 0 <= i < len(words):
        return "B", "B", "B"
    w = words[i]
    if w[:1].isalnum():
        return ("W", *_features(w))
    # Keep an explicit punctuation feature. The first lexical token on the
    # other side can still inform a parenthetical alternation.
    mark = "," if w == "," else "-" if w in ("—", "–", ":", ";") else "P"
    if 0 <= i+step < len(words):
        return (mark, *_features(words[i+step]))
    return mark, "B", "B"


def _context(words: tuple[str, ...], start: int, stop: int) -> tuple[str, ...]:
    left, lm, lw = _near(words, start-1, -1)
    right, rm, rw = _near(words, stop, 1)
    return (left+right, lm, rm, lw, rw, lm + "/" + rm)


@dataclass(frozen=True)
class _Edge:
    source: str
    target: str
    index: int
    direction: int
    raw: dict


@dataclass(frozen=True)
class _Bank:
    index: dict
    profiles: tuple[dict, ...]
    edges: tuple[tuple[_Edge, ...], ...]
    lookup: dict[str, int]


@dataclass(frozen=True)
class _Draft:
    start: int
    stop: int
    edge: _Edge
    text: str
    context: dict


@dataclass(frozen=True)
class _Choice:
    edit: SyntaxEdit
    edge: _Edge
    audit: dict


def _broad(edge: dict) -> bool:
    return bool(edge["baseline"] or edge["sources"]
                or max(edge["ranks"]) == 1 and edge["mean"] >= .70)


def _similar(edge: dict) -> bool:
    features = edge["sim"]
    return (min(r["contexts"] for r in edge["evidence"]) >= 2
            and features["position"][0] >= .70 and features["layout"][0] >= .55
            and min(features["left"][0], features["right"][0]) >= .60
            and features["reciprocal"] >= .10)


def _protected(source: str, target: str) -> bool:
    """Apply earlier scope controls symmetrically, never a pair whitelist."""
    segment = source + " " + target
    return bool(_SCOPE.search(segment) or _BLOCKED.intersection(segment.split()))


def _verified(edge: dict) -> bool:
    """Prune the graph before calling the parser. Thresholds fitted on S84."""
    source, target = edge["u"], edge["v"]
    sim = edge["sim"]
    morphology = min(sim["left"][0], sim["right"][0])
    lexical = min(sim["lw"][1], sim["rw"][1])
    rank = max(edge["ranks"])
    if (not edge["sources"] or edge["mean"] < .69 or edge["h"] < 5
            or rank > 3 or sim["balance"] < .08 or sim["purity"] < .08 or morphology < .80):
        return False
    if edge["multi"]:
        # A particle can be part of a larger unit. Never remove a protected
        # standalone expression by replacing it with a longer one, or vice versa.
        if any(" " not in w and _protected(w, "") for w in (source, target)):
            return False
        return lexical >= .60 and (edge["sources"] >= 2 or (
            sim["reciprocal"] >= .25 and sim["balance"] >= .20))
    return edge["sources"] >= 2 and sim["purity"] >= .20 and not _protected(source, target)


def _compile(raw: dict, diagnostic: bool) -> _Bank:
    if raw.get("version") != _VERSION or not isinstance(raw.get("forms"), dict):
        raise ValueError("Incompatible phrase statistics")
    forms = tuple(raw["forms"])
    ids = {w: i for i, w in enumerate(forms)}
    entries = [[] for _ in forms]
    for i, edge in enumerate(raw["edges"]):
        if not _broad(edge) or not diagnostic and not (_similar(edge) and _verified(edge)):
            continue
        u, v = edge["u"], edge["v"]
        for phrase in (u, v):
            tokens = phrase.split(" ")
            if (not 1 <= len(tokens) <= 4 or phrase not in ids or _norm(phrase) != phrase
                    or any(not _RUSSIAN.fullmatch(w) for w in tokens)):
                raise ValueError("Invalid phrase in statistics")
        for d, (a, b) in enumerate(((u, v), (v, u))):
            entries[ids[a]].append(_Edge(a, b, i, d, edge))
    lookup = _make_index(forms)
    index = {k: [(p, i) for p, i in possibilities if entries[i]]
             for k, possibilities in lookup.items() if any(entries[i] for _, i in possibilities)}
    return _Bank(index, tuple(raw["forms"].values()), tuple(map(tuple, entries)), ids)


@lru_cache(maxsize=2)
def _load_profile(path: Path, diagnostic: bool = False) -> _Bank:
    if not path.is_file():
        raise FileNotFoundError(f"Missing phrase statistics at {path}. See research/meaning_phrases.")
    return _compile(json.loads(path.read_bytes()), diagnostic)


def _support(bank: _Bank, edge: _Edge, ctx: tuple[str, ...]) -> dict:
    src = bank.profiles[bank.lookup[edge.source]]
    dst = bank.profiles[bank.lookup[edge.target]]
    aligned = edge.raw["evidence"]
    layout, left, right, lw, rw, slot = ctx
    native = (src, dst)
    observations = {
        "native_l": min(x["left"].get(left, 0) for x in native),
        "native_r": min(x["right"].get(right, 0) for x in native),
        "native_punct": min(x["layout"].get(layout, 0) for x in native),
        "native_slot": min(x["slot"].get(slot, 0) for x in native),
        "lexical_l": min(x["lw"].get(lw, 0) for x in native) if lw not in ("B", "#", "X", "NAME", "UNKN") else 0,
        "lexical_r": min(x["rw"].get(rw, 0) for x in native) if rw not in ("B", "#", "X", "NAME", "UNKN") else 0,
        "edge_punct": min(x["layout"].get(layout, 0) for x in aligned),
        "edge_slot": min(x["slot"].get(slot, 0) for x in aligned),
        "layout": layout,
    }
    shared = (_similar(edge.raw) and observations["native_punct"] >= 2
              and observations["native_l"] and observations["native_r"])
    observations["similar"] = bool(shared and observations["edge_punct"])
    # The unedited corpus can supply missing punctuation evidence in a
    # high-support edge. The diagnostic "similar" gate above stays unchanged.
    sim = edge.raw["sim"]
    backed = (edge.raw["sources"] >= 2 and min(sim["lw"][1], sim["rw"][1]) >= .80
              and observations["native_slot"] >= 2 and observations["native_punct"] >= 20)
    observations["supported"] = bool(
        shared and (observations["edge_punct"] or backed) and _verified(edge.raw) and (
            observations["edge_slot"] or observations["native_slot"]
            or observations["lexical_l"] and observations["lexical_r"]
        )
    )
    return observations


def _outgoing(tree: _Tree, a: int, b: int) -> _Node | None:
    outside = [w for w in tree[a:b] if not a <= w.head < b]
    if len(outside) != 1:
        return None
    if any(n.pos in ("PROPN", "NUM", "PUNCT", "SYM", "X", "AUX") or n.named
           or n.pos == "VERB" and "VerbForm=Fin" in n.feats for n in tree[a:b]):
        return None
    edge = outside[0]
    allowed = {"advmod", "mark", "cc", "case", "fixed", "discourse", "parataxis", "obl", "det"}
    if edge.rel.partition(":")[0] not in allowed or edge.head < 0:
        return None
    return edge


def _compatible(old: _Node, new: _Node) -> bool:
    if old.rel == new.rel:
        return True
    return {old.rel, new.rel} <= {"advmod", "obl", "discourse", "parataxis"}


def _safe_context(tree: _Tree, start: int, stop: int, head: _Node) -> bool:
    governor = tree[head.head]
    if ("Degree=Cmp" in governor.feats or "Degree=Sup" in governor.feats
            or "PronType=Int" in head.feats or "PronType=Rel" in head.feats):
        return False
    for i, n in enumerate(tree):
        # Do not replace only one part of a fixed construction or its head.
        if not start <= i < stop and start <= n.head < stop and n.rel != "punct":
            return False
        if start-2 <= i < stop+2 and (n.pos == "NUM" or any(c.isdigit() for c in n.word)):
            return False
        if n.head == head.head and ("Polarity=Neg" in n.feats or n.word.casefold() in ("не", "ни")):
            return False
    return True


def _verbal_scope(tree: _Tree, head: _Node) -> bool:
    """Reject degree adverbs and ambiguous readings in conditionals or questions."""
    governor = tree[head.head]
    return (governor.pos == "VERB" and governor.rel not in ("ccomp", "advcl", "acl:relcl")
            and not any(n.head == head.head and n.rel == "mark" for n in tree))


def _strict_shape(source: _Node, target: _Node, edge: _Edge) -> bool:
    if not edge.raw["multi"]:
        return source.rel == target.rel == "advmod" and source.pos == target.pos == "ADV"
    if {source.rel, target.rel} <= {"advmod", "obl", "discourse"}:
        return True
    return (source.rel == target.rel and source.rel in ("cc", "mark", "case")
            and edge.raw["sources"] >= 2)


def _price(edge: _Edge, meta: dict) -> float:
    sim = edge.raw["sim"]
    grammar = (sim["left"][0] + sim["right"][0])/2
    source = min(edge.raw["sources"]/2, 1)
    return round(3.75 - .7*source - .4*grammar - .4*sim["purity"] - .5*edge.raw["mean"]
                 - .4*sim["reciprocal"] - .2*bool(meta["edge_slot"]), 4)


def _prepare(sentence: str, language: str):
    if language not in ("ru", "en"):
        raise ValueError("language must be ru or en")
    if (language == "en" or not sentence or sentence.strip() != sentence or len(sentence) > 950
            or _hazard(sentence) or re.search(r"[…,!?]\s*[-—–]|[`&]", sentence)):
        return None
    spans = tuple(_TOKEN.finditer(sentence))
    words = tuple(s.group() for s in spans)
    if not 4 <= len(words) <= 85 or words[-1] == "?":
        return None
    locked = _frozen(words)
    if locked is None or any(w in (".", "?", "!") and j not in locked for j, w in enumerate(words[:-1])):
        return None
    return spans, words, locked


def _drafts(bank, sentence, spans, words, locked, diagnostic):
    folded = tuple(map(_norm, words))
    for start, stop, index in _hits(folded, bank.index):
        if not bank.edges[index] or locked.intersection(range(start, stop)):
            continue
        if any(not (w.islower() or start+j == 0 and w.istitle()) for j, w in enumerate(words[start:stop])):
            continue
        ctx = _context(folded, start, stop)
        for edge in bank.edges[index]:
            meta = _support(bank, edge, ctx)
            if not diagnostic and not meta["supported"]:
                continue
            phrase = edge.target
            if start == 0 and sentence[0].isupper():
                phrase = phrase[:1].upper() + phrase[1:]
            a, b = spans[start].start(), spans[stop-1].end()
            result = sentence[:a] + phrase + sentence[b:]
            yield _Draft(start, stop, edge, result, meta)


def _search(sentence: str, language: str, model_dir, profile_path, diagnostic=False):
    """Diagnostic mode retains ablations before the strict screen for S103."""
    prepared = _prepare(sentence, language)
    if prepared is None:
        return (), {}
    folder = model_dir or os.environ.get("WASSERMARK_UDPIPE")
    if not folder:
        raise RuntimeError("Set WASSERMARK_UDPIPE to local UDPipe 2.5 models")
    folder = Path(folder).resolve()
    stats = profile_path or os.environ.get("WASSERMARK_PHRASES") or folder/"phrase_contexts.json"
    bank = _load_profile(Path(stats).resolve(), diagnostic)
    spans, words, locked = prepared
    candidates = list(_drafts(bank, sentence, spans, words, locked, diagnostic))
    counts = defaultdict(int, proposed=len(candidates))
    if not candidates:
        return (), dict(counts)
    parser = _load("ru", folder)
    tree = parser.parse(words)
    counts["parsed"] += 1
    if not tree:
        return (), dict(counts)
    answers = {}
    for draft in candidates:
        i, j, edge = draft.start, draft.stop, draft.edge
        if draft.text in answers or not (old := _outgoing(tree, i, j)):
            continue
        safe = _safe_context(tree, i, j, old)
        if not edge.raw["multi"]:
            safe = safe and _verbal_scope(tree, old)
        if not diagnostic and not safe:
            continue
        revised = tuple(_TOKEN.findall(draft.text))
        k = i+len(edge.target.split())
        if len(revised) != len(words)+k-j or len(revised) > 85 or len(draft.text) > 950:
            continue
        second = parser.parse(revised)
        counts["parsed"] += 1
        if not second or not (new := _outgoing(second, i, k)) or not _compatible(old, new):
            continue
        if _anchors(tree, i, j) != _anchors(second, i, k) or not _outside(tree, second, i, j, k):
            continue
        safe = safe and _safe_context(second, i, k, new)
        if not edge.raw["multi"]:
            safe = safe and _verbal_scope(second, new)
        shape = _strict_shape(old, new, edge)
        meta = dict(draft.context, role=old.rel, pos=old.pos, new_role=new.rel, new_pos=new.pos,
                    exact=old.rel == new.rel, shape=shape, safe=safe)
        meta["strict"] = meta["supported"] and safe and shape
        if diagnostic or meta["strict"]:
            tag = "phrases-multi" if edge.raw["multi"] else "phrases-single"
            edit = SyntaxEdit(draft.text, tag, _price(edge, meta))
            answers[edit.text] = _Choice(edit, edge, meta)
    if answers:
        # Keep S96 as the sole producer of any overlapping full-sentence edit.
        earlier = construction_edits(sentence, model_dir=folder)
        for q in earlier:
            if answers.pop(q.text, None) is not None:
                counts["overlap"] += 1
    return tuple(sorted(answers.values(), key=lambda q: (q.edit.cost, q.edit.text))), dict(counts)


def phrase_edits(sentence: str, language: str = "ru", *, model_dir: str | Path | None = None,
                 profile_path: str | Path | None = None) -> tuple[SyntaxEdit, ...]:
    """Offer offline alternatives learned without test text or a manual pair list."""
    choices, _ = _search(sentence, language, model_dir, profile_path)
    return tuple(q.edit for q in choices)
