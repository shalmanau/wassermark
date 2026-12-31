"""Corpus-trained Russian lexical alternatives. The reader never needs any model."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import re

from .meaning_editor import sentences
from .meaning_text import Edit

FILE = "substitute.json.gz"
_WORD = re.compile(r"[а-яё]+(?:-[а-яё]+)*|[a-z]+|\d+|[^\s]", re.I)
_OPAQUE = re.compile(r"\([^)]*\)|\[[^]]*\]|\{[^}]*\}|\S+://\S+|\S+@\S+")
_RUS = re.compile("[а-яё]+", re.I)
_PROTECT = frozenset(
    "Name Surn Patr Geox Orgn UNKN Erro Abbr Init Slng Infr Arch Trad Prdx Apro Anum Poss Ques Dmns Prnt Coll V-be Af-p".split()
)


def _norm(word):
    return word.casefold().replace("ё", "е")


@dataclass(frozen=True)
class _Edge:
    old: tuple[str, ...]
    new: str
    trust: float
    prior: float
    count: int
    entail: float
    style: str


@dataclass(frozen=True)
class _Option:
    start: int
    end: int
    old: str
    new: str
    edge: _Edge
    pos: str
    left: tuple[str, ...]
    right: tuple[str, ...]


class _Bank:
    def __init__(self, path):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        if data["version"] != 1:
            raise ValueError("Incompatible lexical profile")
        self.accept = data.get("accept")
        self.fast = data.get("fast")
        self.frames = data.get("frames")
        self.blind = data.get("blind")
        self.evidence = (
            {(a, b): (ok, n) for a, b, ok, n in self.fast["counts"]}
            if self.fast
            else {}
        )
        self.lex = defaultdict(list)
        self.phrase = defaultdict(list)
        for style, a, b, trust, prior, count, entail in data["prior"]:
            for u, v in ((a, b), (b, a)):
                words = tuple(u.split())
                edge = _Edge(words, v, trust, prior, count, entail, style)
                (self.lex if style == "L" else self.phrase)[words[0]].append(edge)
        forms, self.counts, self.pairs = data["profile"]
        self.idx = {w: i for i, w in enumerate(forms)}

    def uni(self, w):
        return self.counts[self.idx.get(w, 0)]

    def bi(self, a, b):
        return self.pairs[self.idx.get(a, 0)].get(str(self.idx.get(b, 0)), 0)


@lru_cache(maxsize=1)
def _load(folder):
    return _Bank(folder / FILE)


@lru_cache(maxsize=1)
def _models(folder):
    from types import SimpleNamespace
    from .meaning_graph import Graph

    return SimpleNamespace(graph=Graph(folder / "graph.json"))


def _forms(tokens, words, i, bank, graph, floor, unrated):
    term = words[i]
    if not term or not _RUS.fullmatch(term):
        return
    original = tokens[i][0]
    if original.isupper() or i and original[0].isupper():
        return
    parse = graph.parse(term)[0]
    for e in bank.phrase.get(term, ()):
        length = len(e.old)
        if (e.prior if unrated else e.trust) < floor or words[i : i + length] != e.old:
            continue
        if not any(t[0][0].isupper() for t in tokens[i + 1 : i + length]):
            yield e, length, e.new, parse.tag.POS
    if (
        parse.score < 0.28
        or parse.tag.POS not in ("ADJF", "ADVB", "INFN", "NOUN", "VERB")
        or parse.tag.grammemes & _PROTECT
        or parse.tag.animacy == "anim"
    ):
        return
    key = _norm(parse.normal_form)
    for e in bank.lex.get(key, ()):
        if (e.prior if unrated else e.trust) < floor:
            continue
        if key.startswith("не") != e.new.startswith("не") or key.endswith(
            ("ся", "сь")
        ) != e.new.endswith(("ся", "сь")):
            continue
        suggestion = graph.form(parse.tag, e.new)
        if (
            suggestion
            and _norm(suggestion) != term
            and graph.m.word_is_known(suggestion)
            and max(len(suggestion), len(term)) <= 48
        ):
            yield e, 1, suggestion, parse.tag.POS


def _options(text, bank, graph, *, floor=1.50, unrated=False):
    from .meaning_provider import _quotes, _whole

    locks = _quotes(text)
    if locks is None:
        # Keep a malformed quote confined to its paragraph. Avoid the next
        # paragraph as well in case it continues the quotation.
        locks = []
        continuation = False
        for line in re.finditer(r"[^\r\n]+", text):
            spans = _quotes(line[0])
            if spans is None or continuation:
                locks.append(line.span())
            else:
                locks.extend((line.start() + a, line.start() + b) for a, b in spans)
            continuation = spans is None
    locks = sorted(locks + [m.span() for m in _OPAQUE.finditer(text)])
    lock = 0
    for offset, sentence in sentences(text):
        tokens = list(_WORD.finditer(sentence))
        words = tuple(_norm(m[0]) for m in tokens)
        if not 4 <= len(tokens) <= 150:
            continue
        for i, m in enumerate(tokens):
            a = offset + m.start()
            while lock < len(locks) and locks[lock][1] <= a:
                lock += 1
            if len(m[0]) > 48:
                continue
            for edge, length, new, pos in _forms(
                tokens, words, i, bank, graph, floor, unrated
            ):
                j = i + length
                b = offset + tokens[j - 1].end()
                if lock < len(locks) and locks[lock][0] < b or not _whole(text, a, b):
                    continue
                old = text[a:b]
                if old[0].isupper():
                    new = new.capitalize()
                left, right = words[max(0, i - 5) : i], words[j : j + 5]
                if _norm(new) in left[-3:] + right[:3]:
                    continue
                yield _Option(a, b, old, new, edge, pos, left, right)


def _context(bank, op):
    old, new = _norm(op.old).split(), _norm(op.new).split()
    before = op.left[-1] if op.left else "."
    after = op.right[0] if op.right else "."

    # Boundary counts are external attestations only; no test text enters the profile.
    def side(x, y, a, b):
        return [bank.uni(x), bank.uni(y), a, b]

    left = side(old[0], new[0], bank.bi(before, old[0]), bank.bi(before, new[0]))
    right = side(old[-1], new[-1], bank.bi(old[-1], after), bank.bi(new[-1], after))
    return left, right


def _scores(m, options, window=5):
    """Directional and copy scores on identical local windows."""
    seq = []
    for op in options:
        left = " ".join(op.left[-window:])
        r = " ".join(op.right[:window])
        s, t = (
            m.piece.encode(" ".join((left, w, r)).strip(), out_type=str)
            for w in (op.old, op.new)
        )
        seq.extend(((s, s), (s, t), (t, s), (t, t)))
    order = sorted(range(len(seq)), key=lambda i: (len(seq[i][0]), len(seq[i][1])))
    result = [0.0] * len(seq)
    for p in range(0, len(order), 16):
        block = order[p : p + 16]
        sources = [seq[i][0] + ["</s>"] for i in block]
        targets = [seq[i][1] for i in block]
        scores = m.t5.score_batch(sources, targets, max_input_length=0)
        for i, q in zip(block, scores, strict=True):
            result[i] = sum(q.log_probs)
    return [result[i : i + 4] for i in range(0, len(seq), 4)]


def _key(op):
    return " ".join(op.edge.old), op.edge.new


def _evidence(op, counts):
    k = _key(op)
    acc, n = counts.get(k, (0, 0))
    rev, m = counts.get(k[::-1], (0, 0))
    return [
        math.log((a + 1) / (b - a + 1))
        for a, b in ((acc, n), (rev, m), (acc + rev, n + m))
    ] + [math.log1p(v) for v in (n - acc, acc, m - rev, rev, n + m)]


def _morph(graph, word):
    if not word:
        return None
    if word.isdigit():
        return "NUMR"
    if not _RUS.fullmatch(word):
        return "PNCT"
    return str(graph.parse(word)[0].tag.POS)


def _local(op, ctx, graph):
    left, r = op.left, op.right
    a, b = _norm(op.old).split(), _norm(op.new).split()
    before = _morph(graph, left[-1] if left else None)
    after = _morph(graph, r[0] if r else None)
    p, q = _morph(graph, a[-1]), _morph(graph, b[-1])
    freq, coverage, support, drop, gain, delta = ([], [], [], [], [], [])
    for u, v, x, y in ctx:
        freq.append(math.log((v + 10) / (u + 10)))
        coverage.append(math.log1p(x))
        support.append(math.log1p(y))
        drop.append(x >= 10 and y < 2)
        gain.append(y >= 2 and x < 2)
        delta.append(math.log((y + 1) / (x + 1)) - 0.5 * freq[-1])
    morph = []
    if (
        p == q
        and len(a) == len(b) == 1
        and _RUS.fullmatch(a[0])
        and _RUS.fullmatch(b[0])
    ):

        def features(word):
            return {
                tuple(
                    getattr(m.tag, k)
                    for k in (
                        "case",
                        "number",
                        "gender",
                        "tense",
                        "person",
                        "mood",
                        "aspect",
                        "POS",
                    )
                )
                for m in graph.parse(word)
                if m.score > 0.01
            }

        f, g = features(a[0]), features(b[0])
        morph = [1, len(f), len(g), int(f.issubset(g)), int(g.isdisjoint(f))]
    else:
        morph = [0] * 5
    return [
        op.edge.style == "P",
        math.log1p(op.edge.count),
        op.edge.entail,
        len(a),
        len(b),
        len(a) - len(b),
        len(op.new) - len(op.old),
        min(len(a), len(b)),
        len(op.old),
        not left,
        not r,
        abs(len(left) - len(r)),
        p == q,
        str(op.pos) == _morph(graph, b[0]),
        left[-1:] == [","] or left[-1:] == (",",),
        r[:1] == [","] or r[:1] == (",",),
        len(set(b).intersection(left[-3:])),
        len(set(b).intersection(r[:3])),
        len(set(a).intersection(left[-3:])),
        len(set(a).intersection(r[:3])),
        *morph,
        *[
            str(op.pos) == s
            for s in ("VERB", "NOUN", "ADJF", "ADVB", "PREP", "CONJ", "PRCL", "COMP")
        ],
        *[
            j == s
            for j in (before, after)
            for s in (
                "ADJF",
                "NOUN",
                "NPRO",
                "VERB",
                "PREP",
                "CONJ",
                "NUMR",
                "PNCT",
                "ADVB",
                "INFN",
                "PRCL",
            )
        ],
        *freq,
        *coverage,
        *support,
        *drop,
        *gain,
        *delta,
        min(delta),
        sum(delta),
        sum(min(0, k) for k in delta),
        min(support),
        min(support) > 0,
        min(coverage) > 0,
    ]


def _conditional(scores):
    orig, fwd, rev, tgt = scores
    a, b = fwd - orig, rev - tgt
    return [
        orig,
        tgt,
        orig - tgt,
        fwd,
        rev,
        fwd - rev,
        a,
        b,
        a - b,
        min(a, b),
        max(a, b),
        a + b,
        *[min(0, q + w) for q in (a, b, fwd - rev, a - b, a + b) for w in (0, 3, 7)],
    ]


def _prior(op):
    return [op.edge.prior, op.edge.trust]


def _posterior(features, model):
    score = (
        sum(x * w for x, w in zip(features, model["coef"], strict=True)) + model["bias"]
    )
    return 1 / (1 + math.exp(-max(-45, min(45, score))))


def _risk(bank, graph, op, ctx, scores=None, *, unrated=False):
    model = bank.accept if scores else bank.fast
    if not scores and bank.frames:
        model = bank.blind if unrated else bank.fast
        features = [op.edge.prior]
        if not unrated:
            features.append(op.edge.trust)
        features.extend(_local(op, ctx, graph))
        features.extend(_register(op, graph, bank.frames))
        features.extend(_evidence(op, bank.evidence))
        return _trees(features, model)
    features = [*_prior(op), *_local(op, ctx, graph), *_evidence(op, bank.evidence)]
    if scores:
        features.extend(_conditional(scores))
    return _posterior(features, model)


def _cost(prob, enhanced=False):
    if enhanced:
        if prob >= 0.95:
            return 0.75
        if prob >= 0.85:
            return 1 + (0.95 - prob) * 5
        return min(3.0, 2.0 + (0.85 - prob) * 6.5)
    if prob >= 0.985:
        return 0.75
    if prob >= 0.95:
        return 1 + (0.985 - prob) * 10
    return min(3.0, 2.0 + (0.95 - prob) * 6)


def _safe(op, graph):
    a, b = _norm(op.old).split(), _norm(op.new).split()
    if a == b or op.left and b[0] == op.left[-1] or op.right and b[-1] == op.right[0]:
        return False
    if len(a) == len(b) == 1 and _RUS.fullmatch(a[0]) and _RUS.fullmatch(b[0]):
        pa, pb = graph.parse(a[0]), graph.parse(b[0])
        if pa[0].tag.POS in ("NOUN", "ADJF", "VERB", "PRTF", "PRTS"):

            def agreement(item):
                return tuple(
                    getattr(item.tag, k)
                    for k in (
                        "POS",
                        "case",
                        "number",
                        "gender",
                        "tense",
                        "person",
                        "mood",
                    )
                )

            orig = {
                agreement(x)
                for x in pa
                if x.score >= 0.07 and x.tag.POS == pa[0].tag.POS
            }
            target = {agreement(x) for x in pb}
            if not orig.issubset(target):
                return False
    return True


def edits(
    text: str, folder: Path, *, models=None, minimum=0.80, careful=False
) -> list[Edit]:
    """Generate alternatives without knowing the payload or any article ID."""
    folder = Path(folder)
    if not (folder / FILE).is_file():
        return []
    bank = _load(folder)
    if not bank.fast:
        return []
    models = models or _models(folder)
    graph = models.graph
    result = []
    try:
        for op in _options(text, bank, graph, floor=0.75 if bank.frames else 1.5):
            if not _compatible(bank, op, graph) or (
                careful and not _attested(bank, op, graph)
            ):
                continue
            prob = _risk(bank, graph, op, _context(bank, op))
            if prob >= minimum:
                result.append(
                    Edit(
                        op.start,
                        op.end,
                        op.new,
                        _cost(prob, bank.frames is not None),
                        "substitute",
                    )
                )
    finally:
        graph.parse.cache_clear()
    return result


_POS = (
    "UNK",
    "PNCT",
    "NUM",
    "YEAR",
    "ADJF",
    "ADVB",
    "COMP",
    "CONJ",
    "GRND",
    "INFN",
    "INTJ",
    "NOUN",
    "NPRO",
    "NUMR",
    "PRCL",
    "PRED",
    "PREP",
    "PRTF",
    "PRTS",
    "VERB",
    "ADJS",
)
_CASE = ("nomn", "gent", "datv", "accs", "ablt", "loct", "gen2", "loc2")
_MARKS = (".", ",", "!", "?", ";", ":", "—", "-", "«", "»", "(", ")", "[", "]", '"')


def _tag(word, parse):
    """Single compact code for lexical-neighbour context. 0 is unknown."""
    if not word:
        return 0
    if word.isdigit():
        return 3 if len(word) == 4 else 2
    if not word[0].isalpha():
        return 1 + 32 * (_MARKS.index(word) + 1) if word in _MARKS else 1
    tag = parse(word)[0].tag
    pos = str(tag.POS)
    if pos not in _POS:
        return 0
    code = _POS.index(pos)
    if tag.case:
        case = str(tag.case)
        if case in _CASE:
            code += 32 * (_CASE.index(case) + 1)
            if tag.number == "plur":
                code += 32 * len(_CASE)
    return code


def _shapes(i, j, right, r):
    a, b, c, d = i % 32, j % 32, right % 32, r % 32
    return (
        j,
        right,
        b,
        c,
        32 * a + b,
        32 * b + c,
        32 * c + d,
        a * 1024 + 32 * b + c,
        b * 1024 + 32 * c + d,
        b * 1024 + right,
        c * 1024 + j,
        right * 32 + d,
        j * 32 + a,
    )


def _forms_key(op):
    return op.edge.style + " ".join(op.edge.old), op.edge.style + op.edge.new


def _register(op, g, frames):
    x, y = _forms_key(op)
    zero = [0] + [{} for _ in range(len(_shapes(0, 0, 0, 0)) + 1)]
    src = frames.get(x, zero)
    tgt = frames.get(y, zero)
    tags = [
        _tag(w, g.parse)
        for w in ((".", ".") + op.left)[-2:] + (op.right + (".", "."))[:2]
    ]
    before, after = tags[1], tags[2]
    shapes = _shapes(*tags)
    counts = []
    shift = []
    evidence = []
    n, m = src[0], tgt[0]
    for i, k in enumerate(shapes, 1):
        a, b = src[i].get(str(k), 0), tgt[i].get(str(k), 0)
        ca, cb = (a + 0.5) / (n + 20), (b + 0.5) / (m + 20)
        counts.append(math.log1p(b))
        confidence = min(1, n / 50, m / 50, (a + b) / 10)
        value = max(-6, min(6, math.log(cb / ca)))
        shift.append(value * confidence)
        evidence.append(min(1, a / 12, m / 30) * max(0, -value))

    def register(z):
        return math.log((z[-1].get("1", 0) + 1) / (z[-1].get("0", 0) + 1))

    u, v = register(src), register(tgt)
    return [
        u,
        v,
        u - v,
        abs(u - v),
        math.log1p(n),
        math.log1p(m),
        math.log((m + 1) / (n + 1)),
        min(1, m / 30),
        *counts,
        *shift,
        *evidence,
        min(counts),
        max(counts),
        min(shift),
        max(shift),
        sum(shift) / len(shift),
        max(evidence),
        sum(evidence) / len(evidence),
        *[before % 32 == j for j in (2, 3)],
        *[after % 32 == j for j in (2, 3)],
    ]


def _guard(op, g):
    """Reject structural shifts that a local model can misread as fluency."""
    if not _safe(op, g):
        return False
    a, b = _norm(op.old).split(), _norm(op.new).split()
    before = _morph(g, op.left[-1] if op.left else None)
    after = _morph(g, op.right[0] if op.right else None)
    p, q = _morph(g, a[0]), _morph(g, b[0])
    if before == "CONJ" and len(a) == 1 and len(b) > 1:
        return False
    if (
        after == "NOUN"
        and p == "INFN"
        and str(g.parse(op.right[0])[0].tag.case) == "ablt"
    ):
        return False
    if not op.left and p == "CONJ" and len(a) > 1 and q != "CONJ":
        return False
    if p == "CONJ" or q == "CONJ":
        if after in ("CONJ", "PRCL") and len(a) == 1 and len(b) == 1:
            return False
        if before == "CONJ" and q == "CONJ":
            return False
        if op.left and op.left[-1] == "," and len(op.left) > 1:
            if after in ("ADJF", "PRTF", "ADJS", "PRTS") and _morph(g, op.left[-2]) in (
                "ADJF",
                "PRTF",
                "ADJS",
                "PRTS",
            ):
                return False
        if op.right and op.right[0] == "," and len(a) == len(b) == 1:
            return False
        if a[0] in op.left[-4:] + op.right[:4]:
            return False
    if (p == "PREP" or q == "PREP") and after == "NPRO":
        return False
    if p != q and (p == "PREP" or q == "PREP"):
        if after in ("PREP", "PNCT"):
            return False
        if after == "NUMR" and op.right and len(op.right[0]) == 4:
            return False
    if p == "VERB" and g.parse(a[0])[0].tag.tense == "futr":
        return False
    if after in ("NUMR", "PRTF") and p == "NOUN" and q == "NOUN":
        return False
    if len(op.left) >= 2 and op.left[-1].isdigit() and q == "PREP":
        return False
    return True


def _trees(features, model):
    """Match the exporter's float32 split inputs. No dynamic code or pickle."""
    from array import array

    x = array("f", features)
    score = model["bias"]
    for nodes in model["trees"]:
        node = nodes[0]
        while len(node) > 1:
            i, cut, left, right = node
            node = nodes[left if x[i] <= cut else right]
        score += node[0]
    return 1 / (1 + math.exp(-max(-45, min(45, score))))


def _durative(op, g):
    # A time interval can be a deadline. Changing it into an expression
    # of duration requires an ongoing predicate in the same clause.
    ongoing = False
    for side in (op.right, reversed(op.left)):
        for w in side:
            if not (w.isalpha() or w.isdigit()):
                break
            if not _RUS.fullmatch(w):
                continue
            tag = g.parse(w)[0].tag
            if tag.POS in ("VERB", "PRTS", "INFN", "GRND", "PRTF"):
                if tag.aspect != "impf":
                    return False
                ongoing = True
                break
    return ongoing


def _attributive(phrase, right, g):
    if not right or len(phrase) < 2 or _morph(g, phrase[0]) != "PREP":
        return False
    # Even a low-ranked adjectival parse can be the right one before a
    # noun. Include adjectives in a chain of coordinated modifiers.
    attrs = {
        (m.tag.case, m.tag.number)
        for m in g.parse(phrase[-1])
        if m.tag.POS in ("ADJF", "PRTF")
    }
    if not attrs or not _RUS.fullmatch(right[0]):
        return False
    return any(
        m.tag.POS in ("ADJF", "PRTF", "NOUN", "NPRO")
        and (m.tag.case, m.tag.number) in attrs
        for m in g.parse(right[0])
    )


def _compatible(bank, op, g, unrated=False):
    """High-precision grammar checks above the learned acceptability score."""
    if not _guard(op, g):
        return False
    a, b = _norm(op.old).split(), _norm(op.new).split()
    before = _morph(g, op.left[-1] if op.left else None)
    after = _morph(g, op.right[0] if op.right else None)
    p, q = _morph(g, a[0]), _morph(g, b[0])
    # A preposition governs a case. An adverb cannot keep that case
    # automatically. Only allow bare integers whose nominative counting
    # form and genitive construction both use a genitive plural noun.
    if len(a) == len(b) == 1 and p != q and "PREP" in (p, q):
        if not op.right or not re.fullmatch(r"[0-9]{1,3}", op.right[0]):
            return False
        numeral = int(op.right[0])
        if (
            numeral < 5
            or numeral % 10 in (1, 2, 3, 4)
            and numeral % 100 not in (11, 12, 13, 14)
        ):
            return False
        if len(op.right) > 1 and op.right[1] in (".", ",", "-", "—", "/"):
            return False
    if p == q == "PREP" and len(a) != len(b):
        # A gerund-like preposition takes an accusative. An appositional
        # phrase inherits the case of the antecedent, even in a long list.
        for expr in (a, b):
            if len(expr) == 1 and any(x.tag.POS == "GRND" for x in g.parse(expr[0])):
                return False
    if any(_attributive(expr, op.right, g) for expr in (a, b)):
        return False
    if any(expr[:2] == ["на", "протяжении"] for expr in (a, b)) and not _durative(
        op, g
    ):
        return False
    if not bank.frames:
        return True
    if (
        not unrated
        and op.edge.trust < 1.5
        and bank.evidence.get(_key(op), (0, 0))[0] < 4
    ):
        return False
    # Infinitives, finite verbs and direct complements are not interchangeable
    # solely because the verbs have the same transitivity in a lexicon.
    if p in ("VERB", "INFN") and after in ("NOUN", "NPRO", "ADJF"):
        if any(m.tag.case == "ablt" for m in g.parse(op.right[0])):
            return False
    # A rare attributive modifier can form an established technical term.
    if p == "NOUN" and before in ("ADJF", "PRTF") and bank.uni(op.left[-1]) < 10:
        return False
    if p == "PREP" and len(op.left) >= 2 and op.left[-2].isdigit() and before == "NOUN":
        return False
    # Temporal adverbs are particularly ambiguous at a clause boundary.
    if p == "ADVB" and (not op.right or op.right[0] in (".", "?", "!", ";")):
        return False
    if p == "PRCL" and len(a) > 1 and any(x.isdigit() for x in op.left):
        return False
    # A repeated conjunction may introduce a second branch or an apposition.
    if p == "CONJ":
        if a[0] in op.left + op.right or q == "PRCL":
            return False
        if op.left and op.left[-1] in (")", "]"):
            return False
        if (
            op.left
            and op.left[-1] == ","
            and after == "NOUN"
            and len(op.right) > 1
            and op.right[1] == ","
        ):
            return False
    return True


def _attested(bank, op, graph):
    """Extra, writer-only precision cuts for disciplinary terms (S164).

    Distinguish correction of a word choice from changing the name of a
    concept. Only use corpus evidence and syntax here, not a document ID.
    """
    if not bank.frames:
        return True
    a, b = _norm(op.old).split(), _norm(op.new).split()
    if not a or not b:
        return False
    next_word = op.right[0] if op.right else ""
    if b in (["в", "период"], ["в", "ходе"]):
        # A long period and a punctual event are different interpretations.
        # Require corpus support for the resulting prepositional phrase.
        if not (next_word in bank.idx and bank.bi(b[-1], next_word)):
            return False
    if len(a) == len(b) == 1:
        pos = _morph(graph, a[0])
        if pos in {"ADJF", "ADJS", "VERB", "NOUN", "INFN", "PRTF", "PRTS"}:
            pair = _key(op)
            positive, n = bank.evidence.get(pair, (0, 0))
            ok, m = bank.evidence.get(pair[::-1], (0, 0))
            if positive + ok < 3 or 4 * (positive + ok) < n + m:
                return False
            # A change in the relation to the next noun can turn a person
            # into an instrument or change the sense of a reflexive verb.
            # Demand observed object use in these ambiguous constructions.
            if (
                next_word and _morph(graph, next_word) == "NOUN"
                and (
                    (pos in {"VERB", "INFN"} and b[0].endswith(("ся", "сь")))
                    or (pos == "NOUN" and graph.parse(a[0])[0].tag.case == "ablt")
                )
                and (next_word not in bank.idx or not bank.bi(b[0], next_word))
            ):
                return False
            if pos == "ADJF":
                if op.left and op.left[-1] in ("и", "или", "либо"):
                    return False
                if _morph(graph, next_word) == "NOUN" and positive + ok < 15:
                    if next_word not in bank.idx or not bank.bi(b[-1], next_word):
                        return False
            if pos == "NOUN":
                # A word under discussion, e.g. a headword, cannot be
                # swapped in and out of a definition or its subsequent gloss.
                if op.left and op.left[-1] in (
                    "слово",
                    "термин",
                    "понятие",
                    "слова",
                    "название",
                ):
                    return False
    return True
