"""Experimental Russian dependency linearization using attested orders (S116).

Only the writer uses the aggregate profile. No input text is cached. Attestation
of a construction in both directions does not guarantee its interchangeability.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import gzip
from hashlib import file_digest
import json
from itertools import combinations, permutations
from math import log
import os
from pathlib import Path
import re

from .meaning_constructions import _frozen, _hazard
from .meaning_syntax import SyntaxEdit, _Node, _SCOPE, _TEMPORAL, _TOKEN, _Tree, _load, _spell

_VERSION = 2
_ROLES = {
    "nsubj", "obj", "iobj", "advmod", "obl", "nmod", "amod", "det", "xcomp",
    "aux", "cop", "discourse", "advcl", "appos", "acl", "parataxis",
}
_NOMINAL = {"NOUN", "PROPN", "PRON"}
_CLAUSE = {"VERB", "AUX", "ADJ", "ADV", "NOUN", "PROPN"}


def _feat(node: _Node, key: str) -> str:
    return node.feats.partition(key+"=")[2].partition("|")[0]


def _rel(n: _Node) -> str:
    return n.rel.partition(":")[0]


def _head(n: _Node) -> tuple[str, str]:
    if n.pos in ("VERB", "AUX"):
        cl = _feat(n, "VerbForm")
        voice = "P" if "Voice=Pass" in n.feats else ""
        return "V", "V"+cl+voice
    kind = "N" if n.pos in _NOMINAL else n.pos
    return kind, kind


@dataclass(frozen=True)
class _Unit:
    root: int
    start: int
    stop: int
    role: str
    form: str
    fine: str

    @property
    def size(self) -> int:
        return self.stop-self.start


def _topology(tree: _Tree):
    """Compute projective intervals bottom-up. Ignore cyclic or nonprojective units."""
    fan = [[] for _ in tree]
    for i, t in enumerate(tree):
        if t.head >= 0:
            fan[t.head].append(i)
    left = list(range(len(tree)))
    right = [i+1 for i in left]
    size = [1]*len(tree)
    pending = list(map(len, fan))
    leaves = [i for i, count in enumerate(pending) if not count]
    for i in leaves:
        h = tree[i].head
        if h < 0:
            continue
        left[h] = min(left[h], left[i])
        right[h] = max(right[h], right[i])
        size[h] += size[i]
        pending[h] -= 1
        if not pending[h]:
            leaves.append(h)
    spans = [(a, b) if not blocked and n == b-a else None
             for a, b, n, blocked in zip(left, right, size, pending, strict=True)]
    return fan, spans


def _case(tree, fan, root):
    return [i for i in fan[root] if tree[i].rel == "case" and tree[i].pos == "ADP"]


def _prep(t: _Node) -> str:
    return t.word.lower().replace("ё", "е") if re.fullmatch("[А-Яа-яЁё]{1,10}", t.word) else "?"


def _unit(tree, fan, root, start, stop) -> _Unit:
    node = tree[root]
    role = _rel(node)
    detail = role
    if node.pos == "PRON":
        detail += ".p"
    elif node.pos == "PROPN":
        detail += ".name"
    elif role in ("obl", "nmod", "iobj"):
        mark = _case(tree, fan, root)
        detail += "."+_feat(node, "Case")
        if mark:
            detail += "."+_prep(tree[mark[0]])
    elif role == "amod":
        # Separate ordinal and qualitative or relational adjective morphology.
        if "NumType=Ord" in node.feats:
            detail += ".ord"
        elif re.search("ск[а-яё]{2,3}$", node.word.lower()):
            detail += ".rel"
    elif node.pos == "VERB" and role in ("xcomp", "advcl", "acl"):
        detail += "."+_feat(node, "VerbForm")
    size = "1" if stop-start == 1 else "S" if stop-start <= 3 else "L"
    return _Unit(root, start, stop, role, detail, detail+"."+size)


def _windows(tree: _Tree, fan, spans):
    """Adjacent complete dependents are licensed even in a run away from its head."""
    for h, n in enumerate(tree):
        if n.pos not in _CLAUSE or not fan[h]:
            continue
        children = [_Unit(h, h, h+1, "H", "H", "H")]
        for i in fan[h]:
            if not spans[i] or _rel(tree[i]) not in _ROLES:
                continue
            a, b = spans[i]
            while a < i and tree[a].word in (",", ";", ":"):
                a += 1
            while b > i+1 and tree[b-1].word in (",", ";", ":", ".", "!", "?"):
                b -= 1
            children.append(_unit(tree, fan, i, a, b))
        children.sort(key=lambda t: t.start)
        begin = 0
        for stop in range(1, len(children)+1):
            if stop == len(children) or children[stop].start != children[stop-1].stop:
                if stop-begin >= 2:
                    yield h, tuple(children[begin:stop])
                begin = stop


_FRAME = {"H", "obl", "nsubj", "obj", "iobj", "advmod", "xcomp"}


def _complex(tree, row):
    """Treat a contiguous copula, auxiliary and head as one predicate."""
    units = []
    for group in row:
        if group.role == "H" and units and units[-1].role in ("aux", "cop"):
            prior = units.pop()
            group = _Unit(group.root, prior.start, group.stop, "H", "H", "H")
        if (group.role == "H" and units and units[-1].size == 1
                and tree[units[-1].root].word.lower() == "не"):
            group = _Unit(group.root, units.pop().start, group.stop, "H", "H", "H")
        units.append(group)
    return tuple(units)


def _frames(tree, row):
    units = _complex(tree, row)
    v = next((i for i,t in enumerate(units) if t.role == "H"), None)
    if v is None:
        return
    for start in range(max(0, v-4), v+1):
        for stop in range(max(start+2, v+1), min(start+5, len(units))+1):
            frame = units[start:stop]
            if all(g.role in _FRAME for g in frame):
                yield frame


def _frame_key(kinds, row):
    return kinds[0] + "|" + "|".join(g.role for g in row)


def _placement(a, b, stop):
    return "first" if a == 0 else "last" if b == stop else "inside"


def _isolates(tree, spans):
    """Detached adjuncts of a root predicate with existing commas."""
    stop = len(tree) - int(tree[-1].word in (".", "!"))
    for i, t in enumerate(tree):
        if (t.head < 0 or tree[t.head].rel != "root" or not spans[i]
                or t.rel not in ("parataxis", "advcl")):
            continue
        a, b = spans[i]
        while a < i and tree[a].word == ",":
            a += 1
        while b > i+1 and tree[b-1].word in (",", ".", "!"):
            b -= 1
        if (b-a > 18 or b > stop or a and tree[a-1].word != ","
                or b < stop and tree[b].word != ","):
            continue
        if t.rel == "advcl" and "VerbForm=Conv" in t.feats:
            kind = "converb"
        elif t.rel == "parataxis" and tree[a].pos == "ADP" and t.pos == "NOUN":
            kind = "aside"
        elif t.rel == "parataxis" and tree[a].word.lower() == "как" and t.pos == "VERB":
            kind = "comment"
        elif t.rel == "advcl" and tree[a].pos == "SCONJ":
            kind = "clause"
        else:
            continue
        yield i, a, b, kind, _placement(a, b, stop)


def _keys(kinds, u, v):
    return (kinds[0]+"|"+u.role+"|"+v.role, kinds[0]+"|"+u.form+"|"+v.form,
            kinds[1]+"|"+u.fine+"|"+v.fine)


def _triples(kinds, row):
    for i in range(len(row)-2):
        yield kinds[0]+"|"+"|".join(u.role for u in row[i:i+3])


def _observe(tables, tree: _Tree):
    """Accumulate corpus evidence independently of any proposed text."""
    fan, spans = _topology(tree)
    for h, row in _windows(tree, fan, spans):
        kinds = _head(tree[h])
        for a, b in combinations(row, 2):
            for level, key in enumerate(_keys(kinds, a, b)):
                tables[level][key] += 1
        tables[3].update(_triples(kinds, row))
        if tree[h].pos in ("VERB", "AUX", "ADJ", "ADV", "NOUN"):
            tables[4].update(_frame_key(kinds, f) for f in _frames(tree, row))
    for _, _, _, kind, placement in _isolates(tree, spans):
        tables[5][kind+"|"+placement] += 1


@lru_cache(maxsize=2)
def _load_profile(path: Path) -> tuple[dict, ...]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing order profile at {path}. See research/meaning_linearize.")
    with gzip.open(path, "rb") as stream:
        raw = json.loads(stream.read(4_000_000))
    if raw.get("version") != _VERSION or len(raw.get("tables", ())) != 6:
        raise ValueError("Invalid order profile")
    return tuple(raw["tables"])


def _preference(tables, kinds, left, right):
    """Smoothed chance of the new order, conditioned on an unordered pair."""
    forward = _keys(kinds, left, right)
    reverse = _keys(kinds, right, left)
    p = .5
    support = None
    for level, weight in enumerate((2, 24, 12)):
        if forward[level] == reverse[level]:
            continue
        a = tables[level].get(forward[level], 0)
        b = tables[level].get(reverse[level], 0)
        if support is None:
            support = min(a, b)
            if support < 5:
                if left.role == right.role == "obl" and tables[0].get(forward[0], 0) >= 20:
                    return tables[0][forward[0]], .5
                return None
        p = (b+weight*p)/(a+b+weight)
    if support is None and left.role == right.role == "obl":
        support = tables[0].get(forward[0], 0)
    if not support or p < .035:
        return None
    return support, p


def _contextual(tables, kinds, row):
    """Log likelihood relative to the six equiprobable orders of distinct roles."""
    counts = tables[3]
    value = 0.
    for key in _triples(kinds, row):
        h, *roles = key.split("|")
        orders = {"|".join((h, *order)) for order in permutations(roles)}
        total = sum(counts.get(o, 0) for o in orders)
        value += log(len(orders)*(counts.get(key, 0)+3)/(total+3*len(orders)))
    return value


@dataclass(frozen=True)
class _Draft:
    order: tuple[int | str, ...]
    kind: str
    cost: float
    evidence: dict


_FOCUS = re.compile(
    r"(?:также|именно|почему|кем|кому|кто|что|где|когда|зачем|котор\w*|чь\w*|"
    r"куда|откуда|потом|затем|наконец|поочер[её]дно|соответственно|"
    r"почти|практически|чуть|совсем|очень|весьма|крайне|абсолютно|вполне|"
    r"сразу|вновь|снова|лишь|непременно|даже|точно|приблизительно|около)", re.I,
)
_PRONOUN = re.compile(r"(?:который|что|кто|какой|чей|сколько|такой|самый|один)", re.I)
_ROMAN = re.compile("[IVXLCDM]+")


def _possible(tree, g, locked):
    """The unit and every crossed neighbour must stay syntactically complete."""
    if g.size > 28 or g.role not in _FRAME:
        return False
    node = tree[g.root]
    if (g.root in locked or node.pos in ("PART", "SCONJ", "ADP", "CCONJ", "NUM")
            or g.role == "advmod" and node.pos != "ADV"
            or g.role == "nsubj" and _feat(node, "Case") != "Nom"
            or g.role in ("obj", "iobj") and _feat(node, "Case") not in ("Acc", "Dat", "Gen")):
        return False
    if g.role == "obl" and _feat(node, "Case") == "Gen" and not any(
            t.rel == "case" for t in tree[g.start:g.stop]):
        return False
    if any(k in locked and k-1 in locked for k in (g.start, g.stop)):
        return False
    for i in range(g.start, g.stop):
        if i in locked:
            continue
        n = tree[i]
        if g.role == "H" and i != g.root and (n.word.lower() == "не" or _rel(n) in ("aux", "cop")):
            continue
        if (n.pos in ("PUNCT", "SCONJ", "PART", "SYM", "X") or "PronType=Rel" in n.feats
                or _SCOPE.fullmatch(n.word) or "Polarity=Neg" in n.feats
                or _FOCUS.fullmatch(n.word) or _PRONOUN.fullmatch(n.lemma)):
            return False
        if n.pos in ("VERB", "AUX") and "VerbForm=Fin" in n.feats and i != g.root:
            return False
    return True


def _compatible_roles(tree, left, right):
    pair = {left.role, right.role}
    if "nsubj" in pair and pair.intersection(("obj", "iobj")):
        return False
    if "xcomp" in pair and "H" in pair:
        return False
    if pair == {"obl"}:
        # Keep endpoints and directions of motion in their original sequence.
        for g in (left, right):
            if tree[g.start].word.lower() in ("с", "со", "из", "до", "от", "по", "между"):
                return False
    if left.role == "nsubj" and tree[left.root].pos == "PRON" and right.role == "H":
        return False
    if pair == {"advmod"}:
        return False
    return True


def _distance(tree, order):
    mapped = {k: i for i, k in enumerate(order)}
    return sum(abs(mapped[i]-mapped[n.head])-abs(i-n.head)
               for i,n in enumerate(tree) if n.head >= 0 and n.pos != "PUNCT")


def _safe_cut(tree, k):
    if not 0 < k < len(tree):
        return True
    left, right = tree[k-1], tree[k]
    if (left.pos in ("PART", "ADP") or _SCOPE.fullmatch(left.word)
            or _FOCUS.fullmatch(left.word) and left.pos != "SCONJ" or _ROMAN.fullmatch(right.word)):
        return False
    if "NumType=Ord" in left.feats or right.rel in ("fixed", "flat:name"):
        return False
    if (right.word.lower() in ("после", "до", "назад", "спустя")
            and left.pos in ("NUM", "NOUN") and k >= 2 and tree[k-2].pos == "NUM"):
        return False
    if (left.word.lower() in ("время", "момент", "результате", "течение", "начале", "конце")
            and k >= 2 and tree[k-2].pos == "ADP"
            and _feat(right, "Case") == "Gen"):
        return False
    return True


def _safe_order(tree, order):
    """Do not cut an existing constituent at a sensitive boundary."""
    keep = {(i, j) for i, j in zip(order, order[1:]) if isinstance(i, int) and isinstance(j, int)}
    return all((k-1, k) in keep or _safe_cut(tree, k) for k in range(1, len(tree)))


def _arrangements(tables, kinds, tree, h, units, locked):
    """Observed complete role projections plus single moves in short runs."""
    allowed = [_possible(tree, g, locked) for g in units]
    for width in range(2, min(len(units), 5)+1):
        for first in range(len(units)-width+1):
            if not all(allowed[first:first+width]):
                continue
            row = units[first:first+width]
            if row[-1].stop-row[0].start > 40:
                continue
            initial = tables[4].get(_frame_key(kinds, row), 0)
            for changed in permutations(row):
                # Smaller spans cover all permutations that fix an endpoint.
                if changed[0] == row[0] or changed[-1] == row[-1]:
                    continue
                new = tables[4].get(_frame_key(kinds, changed), 0)
                flipped = [(u, v) for u, v in combinations(row, 2) if changed.index(u) > changed.index(v)]
                common = set.intersection(*(set(pair) for pair in flipped))
                if not common and min(initial, new) < 3 or len(flipped) > 5:
                    continue
                if any(not _compatible_roles(tree, u, v) for u,v in flipped):
                    continue
                moves = [g for g in row if g in common and g.role != "H"]
                moved = moves[0].role if moves else "frame"
                evidence = [_preference(tables, kinds, u, v) for u,v in flipped]
                if not all(evidence):
                    continue
                yield row, changed, moved, evidence, initial, new


def _slides(tables, tree, fan, spans, locked):
    base = tuple(range(len(tree)))
    for h, row in _windows(tree, fan, spans):
        if (h in locked or tree[h].pos not in ("VERB", "AUX")
                and not any(_rel(tree[j]) in ("cop", "nsubj") for j in fan[h])):
            continue
        units = _complex(tree, row)
        kinds = _head(tree[h])
        for before, after, moved, evidence, prior, new in _arrangements(tables, kinds, tree, h, units, locked):
            lo, hi = before[0].start, before[-1].stop
            order = base[:lo] + tuple(k for g in after for k in range(g.start, g.stop)) + base[hi:]
            if not _safe_order(tree, order):
                continue
            probabilities = [p for _,p in evidence]
            mean = sum(log(p/(1-p)) for p in probabilities)/len(evidence)
            context = _contextual(tables, kinds, after)-_contextual(tables, kinds, before)
            delta = _distance(tree, order)
            roles = {g.role for g in before}
            late = after[-1].role == "H" and before[-1].role != "H"
            early = after[0].role == "H" and before[0].role != "H"
            change = log((new+2)/(prior+2))
            fee = (1.55 + .16*(len(evidence)-1) + .015*(hi-lo)
                   + .35*late + .24*early + .05*max(-5, min(8, delta))
                   - .32*max(-3., min(3., mean)) - .10*max(-5., min(5., context))
                   - .08*max(-4., min(4., change)))
            kind = "frame" if moved == "frame" else "predicate" if "H" in roles else "sibling"
            summary = dict(roles=[g.role for g in before], moved=moved,
                           head=kinds[1], relation=tree[h].rel, distance=len(evidence),
                           support=min(n for n, _ in evidence), probability=round(min(probabilities), 5),
                           logit=round(mean, 5), context=round(context, 5), length=delta,
                           late=late, early=early, span=hi-lo, prior=prior, target=new)
            yield _Draft(order, kind, round(max(.25, fee), 4), summary)


def _asides(tables, tree, fan, spans, locked):
    """Keep the original governor and move the two delimiting commas together."""
    stop = len(tree) - int(tree[-1].word in (".", "!"))
    detached = list(_isolates(tree, spans))
    if len(detached) != 1:
        return
    i, a, b, kind, current = detached[0]
    h = tree[i].head
    if (i in locked or any(x in locked for x in range(a, b))
            or any(t.word in (":", ";", "—") for j,t in enumerate(tree) if j not in locked)
            or any(tree[j].rel in ("ccomp", "conj") for j in fan[h])
            or tree[a].word.lower() in ("пока", "когда", "как") and kind != "comment"):
        return
    if kind == "aside" and tree[a].word.lower() not in ("по", "согласно"):
        return
    if kind in ("converb", "clause") and (
            any(_SCOPE.fullmatch(tree[j].word) for j in fan[h] if j != i)
            or any(tree[j].word == "," for j in range(a, b))):
        return
    left = a-int(a > 0)
    right = b+int(b < stop)
    keep = tuple(range(left)) + tuple(range(right, stop))
    if len(keep) < 3 or h not in keep:
        return
    if a and b < stop and (not left or right >= stop or tree[right].pos in ("SCONJ", "CCONJ")):
        return
    phrase = tuple(range(a, b))
    places = {0, len(keep)}
    for j in fan[h]:
        if _rel(tree[j]) not in ("nsubj", "obl", "advmod") or not spans[j]:
            continue
        x, y = spans[j]
        if (y <= h and y-1 in keep and tree[y-1].pos != "PUNCT"
                and not (set(range(x, y)) & set(phrase))):
            places.add(keep.index(y-1)+1)
    count = tables[5][kind+"|"+current]
    for slot in sorted(places):
        if slot == left or slot and (tree[keep[slot-1]].pos == "PUNCT" or keep[slot-1] in locked):
            continue
        if slot < len(keep) and (tree[keep[slot]].pos == "PUNCT" or keep[slot] in locked):
            continue
        where = _placement(slot, slot, len(keep))
        target = tables[5].get(kind+"|"+where, 0)
        if min(count, target) < 20:
            continue
        prefix = (",",) if slot else ()
        suffix = (",",) if slot < len(keep) else ()
        order = keep[:slot]+prefix+phrase+suffix+keep[slot:]+tuple(range(stop,len(tree)))
        if not _safe_order(tree, order):
            continue
        ratio = log(target/count)
        summary = dict(roles=[tree[i].rel], moved=kind,
                       head=_head(tree[h])[1], relation=tree[h].rel, distance=abs(slot-left),
                       support=min(count, target), probability=round(target/(count+target), 5),
                       logit=round(ratio, 5), context=0., length=_distance(tree, order),
                       late=False, early=False, span=b-a, prior=count, target=target)
        yield _Draft(order, kind, round(1.25+.02*abs(left-slot)-.2*ratio, 4), summary)


_INTERNAL = {"appos", "nmod", "flat", "amod", "det", "nummod", "compound"}
_NOUNLIKE = {"NOUN", "PROPN", "ADJ", "DET", "NUM"}


def _islands(tree, spans):
    """Nominal islands with a single external root in the original analysis."""
    potential = {}
    for i, t in enumerate(tree):
        if not spans[i] or t.pos not in _NOUNLIKE or _rel(t) not in ("nsubj", "obj", "iobj", "obl"):
            continue
        a, b = spans[i]
        if b-a > 28 or any(tree[j].pos in ("AUX", "VERB", "SCONJ") for j in range(a, b)):
            continue
        for j in range(a, b):
            potential[j] = (i, a, b)
    return potential


def _unchanged(indices, a, b):
    return all(indices[k] == indices[a]+k-a for k in range(a, b))


def _agreement(tree: _Tree, new: _Tree, draft: _Draft, islands) -> str | None:
    order = draft.order
    if len(new) != len(order):
        return None
    status = "exact"
    indices = {k:j for j,k in enumerate(order)}
    for i, t in zip(order, new, strict=True):
        head = order[t.head] if t.head >= 0 else -1
        if isinstance(i, str):
            if i != "," or t.word != i or t.pos != "PUNCT":
                return None
            continue
        n = tree[i]
        if n.word.lower() != t.word.lower():
            return None
        if n.pos == t.pos == "PUNCT":
            continue
        same_arc = n.head == head and n.rel == t.rel
        if same_arc and n.pos == t.pos and n.feats == t.feats:
            continue
        if not isinstance(head, int):
            return None
        if i in islands:
            root, a, b = islands[i]
            if (i != root and a <= head < b and _unchanged(indices, a, b)
                    and _rel(n) in _INTERNAL and _rel(t) in _INTERNAL
                    and n.pos in _NOUNLIKE and t.pos in _NOUNLIKE):
                status = "projection"
                continue
        if not same_arc:
            return None
        # The source surface form and its argument role stay invariant.
        if n.pos != t.pos and not (n.pos in ("NOUN", "PROPN") and t.pos in ("NOUN", "PROPN")
                                   and n.word == t.word and t.word.istitle()):
            return None
        if any(_feat(n, k) != _feat(t, k) for k in (
                "Case", "Number", "VerbForm", "Voice", "Tense", "Polarity", "Mood", "Person")):
            return None
        if status != "projection":
            status = "features"
    return status


@dataclass(frozen=True)
class _Result:
    edit: SyntaxEdit
    audit: dict


def _prepare(sentence: str, language: str):
    if language not in ("ru", "en"):
        raise ValueError("language must be ru or en")
    if (language == "en" or not sentence or sentence.strip() != sentence or len(sentence) > 1200
            or _hazard(re.sub(r"[ \u00a0\u202f]+", " ", sentence))):
        return None
    spans = tuple(_TOKEN.finditer(sentence))
    words = tuple(s.group() for s in spans)
    if not 4 <= len(words) <= 100 or words[-1] == "?" or not (sentence[0].isupper() or sentence[0].isdigit()):
        return None
    locked = _frozen(words)
    if locked is None or any(w in (".", "?", "!") and j not in locked for j,w in enumerate(words[:-1])):
        return None
    return spans, words, locked


def _checked(path, expected):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Different model file: {path}")
    return str(path)


class _Alternative:
    def __init__(self, path):
        from navec import Navec
        from slovnet import Morph, Syntax

        vectors = Navec.load(_checked(path/"navec_news_v1_1B_250K_300d_100q.tar",
                                     "f07270833d78523edc5781538d67038e95b43975e4a7ae757c693b687f9cbfca"))
        self.morph = Morph.load(_checked(path/"slovnet_morph_news_v1.tar",
                                        "54812762a641c742dbfa9c950c4b53bbb469301983077ed01b9f074643d540d3"))
        self.syntax = Syntax.load(_checked(path/"slovnet_syntax_news_v1.tar",
                                          "0759ce82eaac4430f5b4ac27b2444aa6e4b6501ca38c2f45d62467265383d85e"))
        self.morph.navec(vectors)
        self.syntax.navec(vectors)

    def parse(self, words):
        if not words:
            return ()
        tokens = list(words)
        syntax = self.syntax(tokens).tokens
        morph = self.morph(tokens).tokens
        tree = []
        if not len(words) == len(syntax) == len(morph):
            return ()
        for i, (word, dep, tag) in enumerate(zip(words, syntax, morph, strict=True)):
            head = int(dep.head_id)-1
            if (not -1 <= head < len(words) or head == i or int(dep.id) != i+1
                    or tag.text != word or dep.text != word or (head == -1) != (dep.rel == "root")):
                return ()
            feats = "|".join(f"{key}={value}" for key,value in sorted(tag.feats.items()))
            tree.append(_Node(word, word.casefold(), tag.pos, feats, head, dep.rel, tag.pos == "PROPN"))
        roots = [i for i,n in enumerate(tree) if n.head == -1]
        if len(roots) != 1 or _topology(tree)[1][roots[0]] != (0, len(words)):
            return ()
        return tuple(tree)


def _boundary(tree, start):
    """The entire initial frame must move. No detached suffix of an NP or PP."""
    if start == 0:
        return True
    prev = tree[start-1]
    if prev.word in (",", ";"):
        return True
    if (_rel(prev) in ("mark", "cc") and prev.pos in ("SCONJ", "CCONJ")
            and prev.word.lower() in ("что", "но", "а", "и")):
        return start == 1 or tree[start-2].word in (",", ";")
    return False


def _adjunct_kind(tree, group, locked):
    """For the focused probe, admit a prepositional phrase or temporal adverb."""
    first = tree[group.start]
    if group.role == "advmod":
        if group.size == 1 and first.pos == "ADV" and _TEMPORAL.fullmatch(first.word):
            return "temporal"
        return None
    if group.role != "obl" or not _possible(tree, group, locked):
        return None
    if first.pos == "ADP" and first.rel == "case":
        return "prepositional"
    if first.word.isdigit() and group.size >= 2 and any(
            t.rel == "flat" for t in tree[group.start+1:group.stop]):
        return "numeric"
    return None


def _unbroken_frame(tree, lo, subj, h):
    """Do not extract part of a name, repeated adjunct or plural subject."""
    # Adjacent capitals are an unsafe place to split a name, even if a parser
    # attaches the surname to an earlier noun or disagrees on the case.
    for cut in (lo, subj.start, subj.stop):
        if (0 < cut < len(tree) and tree[cut-1].word[:1].isupper() and
                tree[cut].word[:1].isupper() and tree[cut-1].pos not in ("ADP", "CCONJ", "SCONJ")):
            return False
    # The predicate must immediately follow the two full units, up to markers
    # and verbal modifiers. An intervening instrumental PP can be a co-agent.
    if any(n.pos not in ("ADV", "AUX", "PART") for n in tree[subj.stop:h]):
        return False
    if subj.stop < h and any(n.pos == "PART" and n.word.lower() != "не"
                             for n in tree[subj.stop:h]):
        return False
    if _feat(tree[h], "Number") == "Plur" and _feat(tree[subj.root], "Number") == "Sing":
        return False
    if lo and tree[lo-1].word.lower() in ("и", "а", "но"):
        joiner = tree[lo-1].word.lower()
        if any(t.word.lower() == joiner for t in tree[:lo-1]):
            return False
    if lo and tree[lo-1].word == "," and any(
            t.word.lower() == tree[lo].word.lower() for t in tree[max(0,lo-5):lo-1]):
        return False
    if any(t.word.lower() in ("его", "её", "ее", "их") for t in tree[lo:subj.start]):
        return False
    return True


def _initial_swaps(tree, fan, spans, locked):
    """Move a complete pre-verbal subject across an initial adjacent adjunct."""
    base = tuple(range(len(tree)))
    for h, row in _windows(tree, fan, spans):
        if (h in locked or tree[h].pos not in ("VERB", "AUX", "ADJ", "NOUN")
                or tree[h].rel not in ("root", "ccomp", "advcl", "conj")):
            continue
        if not any("VerbForm=Fin" in tree[k].feats for k in (
                h, *(j for j in fan[h] if _rel(tree[j]) in ("aux", "cop")))):
            continue
        for j, subj in enumerate(row):
            if (j == 0 or subj.role != "nsubj" or subj.stop > h or subj.size > 12
                    or not _possible(tree, subj, locked) or tree[subj.start].pos in ("ADP", "CCONJ")
                    or tree[subj.stop].pos in ("PUNCT", "SCONJ", "CCONJ")
                    or tree[subj.start].word[:1].islower() and not tree[subj.start].word.islower()
                    or tree[subj.start].word[:1].isdigit()):
                continue
            types = []
            for start in range(j-1, max(-1, j-4), -1):
                group = row[start]
                lo, hi = group.start, subj.stop
                kind = _adjunct_kind(tree, group, locked)
                if kind is None or subj.start-lo > 16:
                    break
                types.append(kind)
                if not _boundary(tree, lo):
                    continue
                moved = row[start:j]
                if (lo in locked or any(i in locked for i in (subj.start, subj.stop-1))
                        or any(tree[k].word.lower() in ("чего", "которого", "которой", "которых")
                               for k in range(lo, subj.start))
                        or lo == 0 and not (tree[0].word.isdigit() or tree[0].word.istitle())):
                    continue
                order = base[:lo]+base[subj.start:hi]+base[lo:subj.start]+base[hi:]
                if not _safe_order(tree,order) or not _unbroken_frame(tree,lo,subj,h):
                    continue
                duration = len(moved) > 1
                family = "multiple" if duration else types[0]
                cost = .55+.015*(hi-lo)+.2*duration
                evidence = dict(roles=[g.role for g in (*moved,subj)], moved=family,
                                head=_head(tree[h])[1], relation=tree[h].rel, distance=len(moved),
                                support=0, probability=.5, logit=0., context=0., length=_distance(tree,order),
                                late=False, early=False, span=hi-lo, initial=not lo)
                yield _Draft(order, "initial-"+family, round(cost,4), evidence), h, (*moved,subj)
                break


def _preserved_arguments(tree, new, draft, h, units, spans):
    """Both groups must remain entire, with the same external arcs and predicate."""
    if len(new) != len(tree) or h >= len(new):
        return False
    order = draft.order
    if (tree[h].word,tree[h].rel,tree[h].pos) != (new[h].word,new[h].rel,new[h].pos):
        return False
    if tree[h].head != (order[new[h].head] if new[h].head >= 0 else -1):
        return False
    if any(_feat(tree[h], k) != _feat(new[h], k) for k in (
            "VerbForm", "Voice", "Tense", "Polarity", "Mood", "Person", "Gender", "Number")):
        return False
    indices = {k:j for j,k in enumerate(order)}
    _, bounds = _topology(new)
    for group in units:
        r = group.root
        j = indices[r]
        if (new[j].head != h or tree[r].rel != new[j].rel or not bounds[j]
                or _feat(new[j],"Case") != _feat(tree[r],"Case")):
            return False
        # A leading comma belongs to the boundary, whichever unit comes first.
        a, b = spans[r]
        x, y = bounds[j]
        old_ids = [k for k in range(a,b) if tree[k].pos != "PUNCT"]
        new_ids = [order[k] for k in range(x,y) if new[k].pos != "PUNCT"]
        if old_ids != new_ids:
            return False
    return True


def _fronted_search(sentence, language, model_dir, parser=None):
    from .meaning_editor import local_edit

    prepared = _prepare(sentence, language)
    counts = Counter()
    if not prepared:
        return (), counts
    if parser is None:
        folder = model_dir or os.environ.get("WASSERMARK_UDPIPE")
        if not folder:
            raise RuntimeError("Set WASSERMARK_UDPIPE to local UDPipe 2.5 models")
        parser = _load("ru",Path(folder).resolve())
    spans, words, locked = prepared
    tree = parser.parse(words)
    counts["originals"] += 1
    if not tree:
        return (), counts
    fan, bounds = _topology(tree)
    islands = _islands(tree, bounds)
    accepted = []
    for draft, h, units in _initial_swaps(tree, fan, bounds, locked):
        counts["proposed"] += 1
        text = _spell(tree, spans, draft.order)
        if (sentence == text or local_edit(sentence,text,0,draft.kind,draft.cost) is None
                or len(_TOKEN.findall(text)) != len(tree)):
            counts["incompatible"] += 1
            continue
        new = parser.parse(tuple(_TOKEN.findall(text)))
        counts["parsed"] += 1
        if not _preserved_arguments(tree, new, draft, h, units, bounds):
            continue
        status = _agreement(tree, new, draft, islands) or "local"
        cost = draft.cost+(.35 if status == "local" else 0)
        edit = SyntaxEdit(text, "linear-"+draft.kind, round(cost,4))
        accepted.append(_Result(edit,dict(draft.evidence, status=status)))
        counts[status] += 1
        counts["retained"] += 1
    return tuple(accepted), counts


def _search(sentence, language, model_dir, profile_path, parser=None):
    from .meaning_editor import local_edit

    prepared = _prepare(sentence, language)
    counts = Counter()
    if not prepared:
        return (), counts
    folder = model_dir or os.environ.get("WASSERMARK_UDPIPE")
    if not folder and parser is None:
        raise RuntimeError("Set WASSERMARK_UDPIPE to local UDPipe 2.5 models")
    folder = Path(folder or ".").resolve()
    stats = profile_path or os.environ.get("WASSERMARK_ORDER") or folder/"linearizations.json.gz"
    tables = _load_profile(Path(stats).resolve())
    spans, words, locked = prepared
    if parser is None:
        parser = _load("ru", folder)
    tree = parser.parse(words)
    counts["originals"] += 1
    if not tree:
        return (), counts
    fan, bounds = _topology(tree)
    proposals = {}
    islands = _islands(tree, bounds)
    for family in (_slides, _asides):
        for draft in family(tables, tree, fan, bounds, locked):
            counts["proposed"] += 1
            text = _spell(tree, spans, draft.order)
            if text == sentence or text in proposals and proposals[text].cost <= draft.cost:
                continue
            if (len(_TOKEN.findall(text)) != len(draft.order)
                    or local_edit(sentence, text, 0, draft.kind, draft.cost) is None):
                counts["incompatible"] += 1
                continue
            proposals[text] = draft
    choices = []
    for text, draft in sorted(proposals.items(), key=lambda p: (p[1].cost, p[0]))[:32]:
        new = parser.parse(tuple(_TOKEN.findall(text)))
        counts["parsed"] += 1
        if status := _agreement(tree, new, draft, islands):
            edit = SyntaxEdit(text, "linear-"+draft.kind, draft.cost)
            choices.append(_Result(edit, dict(draft.evidence, status=status)))
            counts[status] += 1
            counts["retained"] += 1
            counts[draft.kind] += 1
    return tuple(choices), counts


def linearizations(sentence: str, language: str = "ru", *, model_dir: str | Path | None = None,
                   profile_path: str | Path | None = None) -> tuple[SyntaxEdit, ...]:
    """Return possible Russian order variants for a separate verification step."""
    results, _ = _search(sentence, language, model_dir, profile_path)
    return tuple(result.edit for result in results)

@lru_cache(maxsize=1)
def _load_alternative(path):
    return _Alternative(path)


def fronted_edits(sentence: str, language: str = "ru", *, model_dir: str | Path | None = None,
                  slovnet_dir: str | Path | None = None) -> tuple[SyntaxEdit, ...]:
    """Move a complete initial adjunct after its subject, leaving the predicate fixed.

    UDPipe is used if available. Pass a directory with SlovNet and Navec packs
    to run the optional alternative parser, independently or alongside UDPipe.
    """
    if not _prepare(sentence, language):
        return ()
    folder = model_dir or os.environ.get("WASSERMARK_UDPIPE")
    other = slovnet_dir or os.environ.get("WASSERMARK_SLOVNET")
    choices = {}
    if folder or not other:
        for record in _fronted_search(sentence, language, folder)[0]:
            choices[record.edit.text] = record.edit
    if other:
        alternative = _load_alternative(Path(other).resolve())
        for record in _fronted_search(sentence, language, folder, parser=alternative)[0]:
            edit = record.edit
            if edit.text not in choices or edit.cost < choices[edit.text].cost:
                choices[edit.text] = edit
    return tuple(sorted(choices.values(), key=lambda edit: (edit.cost, edit.text)))
