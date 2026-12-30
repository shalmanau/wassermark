"""S90: local word-order proposals for a downstream reviewer, not a fact check.

All changes are permutations of the supplied words. Commas may follow a moved
clause. The parser sees complete sentences in both orders. Costs are heuristic
and are not probabilities of acceptability.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations as arrangements
import os
from pathlib import Path
import re

from .meaning_syntax import (
    SyntaxEdit, _Edit, _HAZARD, _Node, _QUOTES, _TOKEN, _Tree, _adverbs, _aligned,
    _attributions, _changed, _coordinates, _inversions, _load, _move_frames, _predicate,
    _spell, _subject, _subtree,
)

_RAW_LIMIT = 40
_OUTPUT_LIMIT = 24
_CORE = {"nsubj", "csubj", "obj", "iobj", "ccomp", "xcomp"}
_NOMINAL = {"NOUN", "PROPN", "ADJ", "PRON", "NUM"}
_MOVABLE = {"nsubj", "obj", "iobj", "obl", "advmod", "xcomp"}
_SCOPE = re.compile(
    r"(?i)(?:не|ни|ли|только|даже|именно|лишь|сначала|затем|наконец|поочер[её]дно|"
    r"соответственно|почему|зачем|кто|что|где|когда|котор\w*|чей|"
    r"not|never|only|neither|nor|either|even|just|respectively|then|where|why|who|which)"
)


@dataclass(frozen=True)
class Search:
    """Counts before and after the structural checks, plus ranked alternatives."""
    proposed: int
    parsed: int
    exact: int
    accepted: int
    edits: tuple[SyntaxEdit, ...]


@dataclass(frozen=True)
class _Group:
    role: str
    root: int
    ids: tuple[int, ...]


def _role(node: _Node) -> str:
    return node.rel.partition(":")[0]


def _feature(n: _Node, key: str) -> str:
    return next((x.partition("=")[2] for x in n.feats.split("|") if x.startswith(key+"=")), "")


def _verbal(tree: _Tree, v: int) -> bool:
    n = tree[v]
    return n.pos == "VERB" or (n.pos in ("ADJ", "NOUN", "ADV") and any(
        t.head == v and t.rel in ("cop", "nsubj") for t in tree
    ))


def _block(tree: _Tree, head: int, language: str) -> _Group | None:
    node = tree[head]
    role = _role(node)
    if role not in _MOVABLE or node.pos in ("PART", "SCONJ", "CCONJ", "ADP"):
        return None
    ids = _subtree(tree, head)
    if not ids or len(ids) > 20:
        return None
    for i in ids:
        t = tree[i]
        # A coordinated subject or object may move as one indivisible unit.
        if (t.pos in ("PUNCT", "SCONJ", "PART", "SYM", "X")
                or _SCOPE.fullmatch(t.word) or "Polarity=Neg" in t.feats or "PronType=Rel" in t.feats
                or (t.pos in ("VERB", "AUX") and "VerbForm=Fin" in t.feats)):
            return None
    if role == "nsubj" and language == "ru" and "Case=Nom" not in node.feats:
        return None
    if role in ("obj", "iobj") and language == "ru" and _feature(node, "Case") not in ("Acc", "Dat", "Gen"):
        return None
    if role == "advmod" and node.pos != "ADV":
        return None
    if language == "ru" and role == "obl" and "Case=Gen" in node.feats and not any(
        tree[j].rel == "case" for j in ids
    ):
        # A bare genitive may belong to a neighbouring noun instead.
        return None
    return _Group(role, head, ids)


def _groups(tree: _Tree, v: int, language: str) -> tuple[_Group, ...]:
    """Maximal adjacent dependents. Keep the predicate's auxiliary chain intact."""
    if not _verbal(tree, v):
        return ()
    aux = {k for k, t in enumerate(tree)
           if t.head == v and t.rel in ("aux", "aux:pass", "cop", "compound:prt", "fixed")}
    for j, t in enumerate(tree):
        if t.head != v or t.rel in ("mark", "cc"):
            continue
        if t.pos == "PART" or "Polarity=Neg" in t.feats or _SCOPE.fullmatch(t.word):
            # Keep a preverbal negation with the predicate. Do not separate it
            # from an auxiliary or allow any dependent into that interval.
            if (language == "ru" and t.word.casefold() == "не" and j+1 in aux | {v}
                    and _subtree(tree, j) == (j,)):
                aux.add(j)
            else:
                return ()
    a, b = min(aux | {v}), max(aux | {v})
    if any(tree[j].head != v or tree[j].rel != "advmod" for j in range(a, b+1) if j not in aux and j != v):
        return ()
    groups = [_Group("v", v, tuple(range(a, b+1)))]
    for j, t in enumerate(tree):
        if t.head == v and not a <= j <= b and (g := _block(tree, j, language)):
            groups.append(g)
    groups.sort(key=lambda g: g.ids[0])
    left = right = next(j for j, g in enumerate(groups) if g.root == v)
    while left > 0 and groups[left-1].ids[-1]+1 == groups[left].ids[0]:
        left -= 1
    while right+1 < len(groups) and groups[right].ids[-1]+1 == groups[right+1].ids[0]:
        right += 1
    groups = groups[left:right+1]
    if not 2 <= len(groups) <= 6:
        return ()
    return tuple(groups)


def _orders(n: int):
    """Cover single relocations first. Also allow small rearrangements."""
    base = tuple(range(n))
    if n <= 5:
        for alt in arrangements(base):
            if alt != base:
                yield alt
    else:
        seen = set()
        for i in base:
            rest = base[:i] + base[i+1:]
            for j in base:
                alt = rest[:j] + (i,) + rest[j:]
                if i != j and alt not in seen:
                    seen.add(alt)
                    yield alt


def _price(tree: _Tree, groups: tuple[_Group, ...], order: tuple[int, ...], language: str):
    positions = [order.index(i) for i in range(len(groups))]
    roles = [g.role for g in groups]
    v = roles.index("v")
    head = groups[v].root
    subject = roles.index("nsubj") if "nsubj" in roles else None
    if language == "en":
        # English arguments are position-sensitive. Only move modifiers.
        fixed = [i for i, g in enumerate(groups) if g.role not in ("advmod", "obl")]
        if [i for i in order if i in fixed] != fixed:
            return None
        if any(positions[i] not in (0, len(groups)-1) and positions[i] != i
               for i, g in enumerate(groups) if g.role == "obl"):
            return None
        if any(positions[i] == 0 and i for i, g in enumerate(groups) if g.role == "obl"):
            return None  # Introduce the fronting comma separately.
    inversions = [(i, j) for i in range(len(groups)) for j in range(i+1, len(groups))
                  if positions[i] > positions[j]]
    involved = {k for pair in inversions for k in pair}
    cost = 0.45 + 0.16 * len(inversions) + 0.15 * (len(involved)-2)
    kind = "adjacent" if len(inversions) == 1 else "local"
    if tree[head].rel != "root":
        cost += 0.15
    if positions[v] == len(groups)-1 and v != len(groups)-1:
        cost += 0.65
    if positions[v] == 0 and v != 0:
        cost += 0.35
    for i, j in inversions:
        pair = {roles[i], roles[j]}
        if "nsubj" in pair and "v" in pair:
            assert subject is not None
            if tree[groups[subject].root].pos == "PRON" and positions[subject] > positions[v]:
                return None
            cost += 0.6
            kind = "subject"
        if "xcomp" in pair:
            cost += 0.85
            kind = "infinitive"
        if pair & {"obj", "iobj"}:
            if "nsubj" in pair:
                cost += 1.1
            if "v" in pair:
                cost += 0.7
                kind = "object"
        if pair == {"obl"}:
            first = tree[groups[i].ids[0]].word.casefold()
            second = tree[groups[j].ids[0]].word.casefold()
            if first in ("из", "от", "с", "со", "from", "between") and second in (
                "в", "до", "на", "к", "to", "through", "until",
            ):
                return None
        if pair == {"advmod"}:
            cost += 0.7
    if any(tree[groups[i].root].pos == "PRON" and groups[i].role != "nsubj"
           for i in involved):
        cost += 0.55
    if language == "ru":
        # In a neutral report a subject before the predicate and a final
        # object are often less marked. A passive can introduce its subject.
        if subject is not None and subject > v and positions[subject] < positions[v]:
            cost -= 0.8
            if len(groups) > 2 and positions[subject] == 0 and positions[v] != len(groups)-1:
                cost -= 0.6
        if positions[v] == 0 and v != 0 and "Voice=Pass" not in tree[head].feats:
            cost += 1.0
        if positions[v] == len(groups)-1 and v != len(groups)-1:
            cost += 0.8
        if "VerbForm=Part" in tree[head].feats and "Variant=Short" not in tree[head].feats:
            cost += 0.8
        for i in involved:
            g = groups[i]
            if g.role == "advmod" and positions[i] > positions[v] and i < v:
                cost += 0.45
            if g.role in ("obj", "iobj") and i > v and positions[i] < positions[v]:
                cost += 0.65
        if any(tree[j].word.casefold() == "не" for j in groups[v].ids):
            cost += 1.2
    return max(0.35, cost), kind


def _local(tree: _Tree, language: str):
    identity = tuple(range(len(tree)))
    for v in range(len(tree)):
        if not (groups := _groups(tree, v, language)):
            continue
        a, b = groups[0].ids[0], groups[-1].ids[-1]+1
        if a and _SCOPE.fullmatch(tree[a-1].word) and tree[a-1].pos == "PART":
            continue
        for order in _orders(len(groups)):
            score = _price(tree, groups, order, language)
            if score is None:
                continue
            moved = tuple(i for j in order for i in groups[j].ids)
            yield *score, identity[:a] + moved + identity[b:]
        # Merge a fronted English adjunct with its comma, preserving arguments.
        if language == "en" and a == 0 and groups[-1].role == "obl" and groups[0].role == "nsubj":
            start = groups[-1].ids[0]
            yield 1.0, "frame", groups[-1].ids + (",",) + identity[:start] + identity[b:]


def _clause(tree: _Tree, language: str):
    """Move a complete peripheral adverbial clause around the main clause."""
    identity = tuple(range(len(tree)))
    stop = len(tree)-1 if tree[-1].word in (".", "!") else len(tree)
    for i, t in enumerate(tree):
        if (t.rel != "advcl" or t.head < 0 or tree[t.head].rel != "root"
                or not any(n.rel == "mark" and n.head == i for n in tree)):
            continue
        group = _subtree(tree, i)
        if not group:
            continue
        a, b = group[0], group[-1]+1
        a += tree[a].word == ","
        b -= tree[b-1].word == ","
        if (b-a < 3 or stop-b+a < 4 or tree[a].pos != "SCONJ"
                or any(n.word in (":", ";", "—") or n.rel == "conj" for n in tree)):
            continue
        if a == 0 and b < stop and tree[b].word == ",":
            bridge = (b,) if language == "ru" else ()
            yield 1.7, "clause-final", identity[b+1:stop] + bridge + identity[:b] + identity[stop:]
        elif a > 0 and b == stop:
            comma = tree[a-1].word == ","
            if comma or language == "en":
                yield 1.7, "clause-initial", identity[a:b] + (",",) + identity[:a-comma] + identity[stop:]


def _candidates(tree: _Tree, language: str):
    yield from _local(tree, language)
    yield from _clause(tree, language)
    yield from _coordinates(tree, language)
    for i, n in enumerate(tree):
        if n.rel not in ("root", "ccomp", "conj", "advcl", "acl:relcl", "parataxis"):
            continue
        if not (pred := _predicate(tree, i)):
            continue
        subject = _subject(tree, i)
        yield from _adverbs(tree, i, pred, language)
        if any(t.head == i and t.rel == "conj" and t.pos in ("VERB", "AUX") for t in tree):
            continue
        yield from _attributions(tree, i, subject, language)
        # More distant frame moves can cross an entire argument group.
        yield from _move_frames(tree, i, pred, subject, language)
        if language == "ru":
            yield from _inversions(tree, i, pred, subject)


def _quality(tree: _Tree, candidate: _Tree, order: _Edit, kind: str) -> float | None:
    """Retain essential roles. Flag disagreements elsewhere for downstream review."""
    if len(candidate) != len(order):
        return None
    if _aligned(tree, candidate, order, coordination=kind == "coordinate"):
        return 0.0
    if kind == "coordinate":
        return None
    penalty = 0.0
    for j, (n, index) in enumerate(zip(candidate, order, strict=True)):
        if isinstance(index, str):
            if n.word != "," or n.rel != "punct":
                return None
            continue
        t = tree[index]
        if n.word.casefold() != t.word.casefold():
            return None
        if t.pos == "PUNCT" and n.pos == "PUNCT":
            continue
        old, new = _role(t), _role(n)
        head = order[n.head] if n.head >= 0 else -1
        if old in _CORE or new in _CORE or t.pos in ("VERB", "AUX", "PART", "NUM") or old == "root":
            if old != new or t.head != head or t.pos != n.pos:
                return None
            if (old in _CORE and _feature(t, "Case") != _feature(n, "Case")):
                return None
        if t.pos != n.pos:
            if not (t.pos in _NOMINAL and n.pos in _NOMINAL and
                    _feature(t, "Case") and _feature(t, "Case") == _feature(n, "Case")):
                return None
            penalty += 0.4
        if old != new:
            if {old, new} <= {"appos", "flat", "nmod", "compound", "amod"}:
                penalty += 0.4
            elif {old, new} <= {"advmod", "obl"}:
                penalty += 0.45
            else:
                return None
        if t.head != head:
            # Never migrate a modifier between events or across a core argument.
            if t.head < 0 or not isinstance(head, int) or head < 0:
                return None
            if (old not in ("appos", "flat", "nmod", "amod", "compound")
                    or tree[t.head].pos not in _NOMINAL or tree[head].pos not in _NOMINAL
                    or abs(t.head-head) > 2):
                return None
            penalty += 0.65
        if t.feats != n.feats or t.rel != n.rel:
            penalty += 0.15
        if penalty > 1.6:
            return None
    return max(0.1, penalty)


def _bound(tree: _Tree, order: _Edit) -> bool:
    """Keep negations and unambiguous preverbal particles with their hosts."""
    for i, t in enumerate(tree[:-1]):
        if t.word.casefold() not in ("не", "уже", "также", "ещё", "еще", "not", "already", "also"):
            continue
        j = order.index(i)
        if j+1 < len(order) and order[j+1] == i+1:
            continue
        if t.word.casefold() in ("не", "not"):
            return False
        # A change in placement inside an auxiliary chain is less risky.
        if tree[i+1].pos in ("VERB", "AUX") and not any(
            0 <= k < len(order) and isinstance(order[k], int)
            and tree[order[k]].pos in ("VERB", "AUX") and order[k] == t.head
            for k in (j-1, j+1)
        ):
            return False
        if j+1 >= len(order) or not isinstance(order[j+1], int):
            return False
        if tree[order[j+1]].pos in ("PUNCT", "PRON") or tree[order[j+1]].rel == "nsubj":
            return False
    return True


def search(sentence: str, language: str = "ru", *, model_dir: str | Path | None = None) -> Search:
    """Generate and reparse single local permutations. No text is cached."""
    if language not in ("ru", "en"):
        raise ValueError("language must be ru or en")
    empty = Search(0, 0, 0, 0, ())
    if len(sentence) > 1200 or sentence != sentence.strip() or _HAZARD.search(sentence):
        return empty
    spans = tuple(_TOKEN.finditer(sentence))
    words = tuple(s.group() for s in spans)
    if not 3 <= len(words) <= 90 or words[-1] == "?":
        return empty
    protected = [i for i, w in enumerate(words) if _QUOTES.fullmatch(w)]
    if len(protected) % 2:
        return empty
    frozen = {i for a, b in zip(protected[::2], protected[1::2], strict=True) for i in range(a, b+1)}
    if any(w in (".", "?", "!") and j not in frozen for j, w in enumerate(words[:-1])):
        return empty
    folder = model_dir or os.environ.get("WASSERMARK_UDPIPE")
    if not folder:
        raise RuntimeError("Set WASSERMARK_UDPIPE to local UDPipe 2.5 models")
    parser = _load(language, Path(folder).resolve())
    tree = parser.parse(words)
    if not tree:
        return empty
    numbers = re.findall(r"\d+", sentence)
    lexical = re.findall(r"\w+", sentence.casefold())
    drafts = {}
    for prior, kind, order in _candidates(tree, language):
        left, right = _changed(order, len(tree))
        if any(i in frozen for i in range(left, right)):
            continue
        if sorted(i for i in order if isinstance(i, int) and words[i] != ",") != [
            i for i, w in enumerate(words) if w != ","
        ]:
            continue
        if not _bound(tree, order):
            continue
        value = _spell(tree, spans, order)
        if value == sentence or re.findall(r"\d+", value) != numbers:
            continue
        tokens = re.findall(r"\w+", value.casefold())
        if lexical == tokens or sorted(lexical) != sorted(tokens):
            continue
        score = prior + 0.03 * (right-left)
        if value not in drafts or score < drafts[value][0]:
            drafts[value] = (score, kind, order)
    ranked = sorted(drafts.items(), key=lambda item: (item[1][0], item[0]))[:_RAW_LIMIT]
    results = []
    exact = 0
    for value, (cost, kind, order) in ranked:
        parsed = parser.parse(tuple(_TOKEN.findall(value)))
        penalty = _quality(tree, parsed, order, kind)
        if penalty is None:
            continue
        exact += penalty == 0.0
        prefix = "permute" if not penalty else "relaxed"
        results.append(SyntaxEdit(value, f"{prefix}-{kind}", round(cost + penalty + bool(penalty), 3)))
    results.sort(key=lambda edit: (edit.cost, edit.text))
    return Search(len(drafts), len(ranked), exact, len(results), tuple(results[:_OUTPUT_LIMIT]))


def permutations(sentence: str, language: str = "ru", *, model_dir: str | Path | None = None) -> tuple[SyntaxEdit, ...]:
    """Return possible edits in ascending risk order for a separate validator."""
    return search(sentence, language, model_dir=model_dir).edits
