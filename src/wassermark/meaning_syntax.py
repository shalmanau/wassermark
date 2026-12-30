"""Experimental, reversible adjunct placement for Russian and English prose.

The local UDPipe 2.5 models are optional, have their own non-commercial
licence, and are never downloaded by this module. Set WASSERMARK_UDPIPE to
their directory. Matching parses do not establish semantic equivalence.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from itertools import permutations, product
import os
from pathlib import Path
import re
from threading import RLock

_MODELS = {
    "ru": ("russian-syntagrus.udpipe", "16894d425ee328ace668a9d2f7ea5ff945468247d146333e8688f9200fa114e2"),
    "en": ("english-ewt.udpipe", "784bd0fa85e3d831fd02a55290d0acfd05c953159dc38cc33d52e1b28add9957"),
}
_TOKEN = re.compile(r"[0-9]+(?:[.:,][0-9]+)+|\w+(?:[-'’]\w+)*|[^\s]")
_SCOPE = re.compile(
    r"\b(?:не|ни|лишь|только|даже|именно|же|бы|ли|или|либо|тоже|всего|уже|"
    r"ещ[ёе]|как|если|хотя|якобы|ровно|сначала|вместо|"
    r"neither|nor|no|not|never|only|even|just|either|or|if|unless|exactly|also|yet)\b",
    re.IGNORECASE,
)
_BOUNDARY = frozenset({",", ".", ";", ":", "!", "?", "—", "–", "…"})
# Do not operate inside or across quotes, parentheses, URLs, markup, or dialogue.
_PROTECTED = re.compile(r"""[\[\]{}()«»"“”„‘’<>/@\\_\t\r\n]|^[-—–]|[^\S ]|  """)
_Index = tuple[int, ...]
_Order = tuple[int | None, ...]


@dataclass(frozen=True)
class SyntaxAnalysis:
    """Three stages of the screen. Each sorted set includes the input."""

    proposed: tuple[str, ...]
    equivalent: tuple[str, ...]
    options: tuple[str, ...]


@dataclass(frozen=True)
class _Node:
    word: str
    lemma: str
    pos: str
    feats: str
    head: int
    rel: str
    named: bool = False


_Tree = tuple[_Node, ...]


_local_parses = ContextVar("wassermark_request_parses", default=None)


@contextmanager
def parse_session():
    """Share repeated parses only inside one synchronous rewrite request."""
    cache = {}
    handle = _local_parses.set(cache)
    try:
        yield cache
    finally:
        cache.clear()
        _local_parses.reset(handle)


class _Parser:
    def __init__(self, path: Path, expected_digest: str):
        try:
            from ufal.udpipe import Model, Pipeline
        except ImportError as exc:
            raise RuntimeError("The syntax experiment needs ufal.udpipe==1.4.0.1") from exc
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_digest:
                raise ValueError(f"Unexpected UDPipe 2.5 weights in {path}")
        # The SWIG pipeline borrows the model. Keep the owner alive.
        self.model = Model.load(str(path))
        if self.model is None:
            raise OSError(f"Cannot load {path}")
        self.pipeline = Pipeline(self.model, "horizontal", Pipeline.DEFAULT, Pipeline.DEFAULT, "conllu")
        self.lock = RLock()

    def parse(self, words: tuple[str, ...]) -> _Tree:
        cache = _local_parses.get()
        if cache is None:
            return self._parse(words)
        key = (self, tuple(words))
        if key in cache:
            return cache[key]
        tree = self._parse(key[1])
        if len(cache) < 2800 and len(words) <= 144:
            cache[key] = tree
        return tree

    def _parse(self, words: tuple[str, ...]) -> _Tree:
        from ufal.udpipe import ProcessingError
        error = ProcessingError()
        with self.lock:
            data = self.pipeline.process(" ".join(words), error)
        if error.occurred():
            raise RuntimeError("UDPipe failed to parse the sentence")
        nodes = []
        for line in data.splitlines():
            if line and not line.startswith("#"):
                row = line.split("\t")
                if len(row) != 10 or row[0] != str(len(nodes) + 1):
                    return ()
                nodes.append(_Node(row[1], row[2].casefold(), row[3], row[5], int(row[6]) - 1, row[7],
                                   row[2][:1].isupper()))
        if (tuple(n.word for n in nodes) != words
                or any(not -1 <= n.head < len(words) for n in nodes)
                or sum(n.head == -1 for n in nodes) != 1):
            return ()
        return tuple(nodes)


@lru_cache(maxsize=2)
def _load(language: str, folder: Path) -> _Parser:
    name, digest = _MODELS[language]
    return _Parser(folder / name, digest)


def _subtree(tree: _Tree, root: int) -> _Index:
    """Only contiguous, complete subtrees may move."""
    ids = {root}
    while True:
        extra = {i for i, n in enumerate(tree) if n.head in ids} - ids
        if not extra:
            break
        ids.update(extra)
    if max(ids) - min(ids) + 1 != len(ids):
        return ()
    return tuple(sorted(ids))


def _adjunct(tree: _Tree, i: int, language: str) -> _Index:
    """Filter obliques by preposition and case. Some are obligatory arguments."""
    n = tree[i]
    if n.rel not in ("obl", "obl:tmod") or n.pos not in ("NOUN", "PROPN", "NUM"):
        return ()
    ids = _subtree(tree, i)
    if not 2 <= len(ids) <= 7:
        return ()
    first = tree[ids[0]]
    if first.pos != "ADP" or first.rel != "case" or first.head != i:
        return ()
    if any(tree[j].pos not in ("NOUN", "PROPN", "NUM", "DET", "ADJ") for j in ids[1:]):
        return ()
    p = first.word.casefold()
    if language == "ru":
        local = p in ("в", "во", "на", "при") and "Case=Loc" in n.feats
        time = p == "после" or (p in ("с", "со", "до", "к", "через", "в", "во")
                                and any(tree[j].word.isdecimal() for j in ids[1:]))
        return ids if local or time else ()
    return ids if p in ("at", "in", "on", "during", "after", "before") else ()


def _render(tree: _Tree, spans: tuple[re.Match, ...], start: int, stop: int, order: _Order) -> str:
    """Copy the surroundings verbatim. None marks a fronted English comma."""
    words = []
    for k, i in enumerate(order):
        if i is None:
            words[-1] += ","
            continue
        node = tree[i]
        word = node.word
        if start == 0:
            if i == 0 and k and node.pos != "PROPN" and not (
                (len(word) > 1 and word.isupper()) or word == "I"
            ):
                word = word[:1].lower() + word[1:]
            if not k:
                word = word[:1].upper() + word[1:]
        words.append(word)
    source = spans[0].string
    return source[:spans[start].start()] + " ".join(words) + source[spans[stop - 1].end():]


def _clause(tree: _Tree, v: int, language: str) -> tuple[int, int, _Index] | None:
    """Bound one finite predicate. Never cross a clausal boundary."""
    verb = tree[v]
    if verb.pos != "VERB" or verb.rel not in ("root", "ccomp", "conj", "advcl"):
        return None
    aux = tuple(i for i, n in enumerate(tree) if n.head == v and n.rel in ("aux", "aux:pass"))
    pred = tuple(sorted((*aux, v)))
    if not any("VerbForm=Fin" in tree[i].feats for i in pred) or pred[-1] - pred[0] + 1 != len(pred):
        return None
    start, stop = 0, len(tree)
    for i, n in enumerate(tree):
        if n.word in _BOUNDARY or n.pos in ("SCONJ", "CCONJ"):
            # English uses a comma between a fronted frame and the subject.
            if language == "en" and n.word == "," and i < v and n.head == v and start == 0:
                continue
            if i < v:
                start = i + 1
            else:
                stop = i
                break
    if language == "en" and (start or stop < len(tree) - 1 or verb.rel != "root"):
        return None
    if not start <= pred[0] <= pred[-1] < stop:
        return None
    for i in range(start, stop):
        n = tree[i]
        if (n.pos in ("PART", "SYM", "X") or "Polarity=Neg" in n.feats or _SCOPE.search(n.word)
                or (n.pos in ("VERB", "AUX") and i not in pred)
                or (n.pos == "PUNCT" and n.word != ",")):
            return None
    return start, stop, pred


def _orders(tree: _Tree, v: int, language: str, start: int, stop: int, pred: _Index):
    """Enumerate the same family from every permitted starting order."""
    groups = []
    subjects = []
    for i in range(start, stop):
        if tree[i].head != v:
            continue
        if tree[i].rel in ("nsubj", "nsubj:pass"):
            subjects.append(_subtree(tree, i))
        moved = _adjunct(tree, i, language)
        if moved and start <= moved[0] and moved[-1] < stop:
            groups.append(moved)
    if not 1 <= len(groups) <= 2 or len(subjects) > 1:
        return
    subject = subjects[0] if subjects else ()
    if subjects and (not subject or subject[0] < start or subject[-1] >= stop):
        return
    if not subject and (language == "en" or "Number=Plur" not in tree[pred[0]].feats):
        return
    commas = [i for i in range(start, stop) if tree[i].word == ","]
    if commas and (language != "en" or len(commas) != 1):
        return
    moved = {i for group in groups for i in group}
    spine = tuple(i for i in range(start, stop) if i not in moved and i not in commas)
    # A finite predicate with tightly bound auxiliaries. Keep both arguments
    # and their order. Avoid exposing a bare VS inversion at a sentence edge.
    if spine[:len(subject + pred)] == subject + pred:
        before = subject
    elif (language == "ru" and subject and spine[:len(pred + subject)] == pred + subject):
        before = ()
    else:
        return
    if len(spine) <= len(pred):
        return
    after = spine[len(before):]
    for arrangement in permutations(groups):
        for slots in product((0, 1, 2) if language == "ru" else (0, 2), repeat=len(groups)):
            if tuple(sorted(slots)) != slots:
                continue
            front, middle, end = (
                tuple(j for group, position in zip(arrangement, slots) if position == slot for j in group)
                for slot in range(3)
            )
            if not before and subject and not front:
                continue
            if middle and (not before or (after == pred and not end)):
                continue
            if language == "en" and slots.count(0) > 1:
                continue
            # A trailing frame placed before a subordinate clause can acquire
            # a different scope. Keep it at the front or beside the subject.
            if end and stop < len(tree) and tree[stop].word not in (".", "!"):
                continue
            comma = (None,) if language == "en" and front else ()
            yield front + comma + before + middle + after + end


def _proposals(text: str, tree: _Tree, language: str) -> dict[str, _Order]:
    spans = tuple(_TOKEN.finditer(text))
    identity = tuple(range(len(tree)))
    best = {text: identity}
    for v in range(len(tree)):
        bounds = _clause(tree, v, language)
        if not bounds:
            continue
        start, stop, pred = bounds
        group = {}
        for order in _orders(tree, v, language, start, stop, pred):
            value = _render(tree, spans, start, stop, order)
            if re.findall(r"\d+", value) != re.findall(r"\d+", text):
                continue
            group[value] = identity[:start] + order + identity[stop:]
        # If the source itself cannot be rendered, the move has no inverse.
        if text in group and len(group) > len(best):
            best = group
    return best


def _same_tree(source: _Tree, candidate: _Tree, order: _Order) -> bool:
    """Align the *entire* dependency graph, including unaffected clauses."""
    if len(candidate) != len(order):
        return False
    mapped = [i for i in order if i is not None]
    if sorted(mapped) != [i for i, n in enumerate(source) if i in mapped or n.word != ","]:
        return False
    for node, i in zip(candidate, order, strict=True):
        if i is None:
            if node.word != "," or node.rel != "punct":
                return False
            continue
        old = source[i]
        head = -1 if node.head < 0 else order[node.head]
        if ((old.word.casefold(), old.lemma, old.pos, old.feats, old.rel, old.head)
                != (node.word.casefold(), node.lemma, node.pos, node.feats, node.rel, head)):
            return False
    return True


def analyze_syntax(sentence: str, language: str = "ru", *, model_dir: str | Path | None = None) -> SyntaxAnalysis:
    """Screen a single sentence. Do not retain text after this call."""
    if language not in _MODELS:
        raise ValueError("language must be 'ru' or 'en'")
    single = (sentence,)
    words = tuple(_TOKEN.findall(sentence))
    if (not 4 <= len(words) <= 80 or len(sentence) > 1024 or sentence != sentence.strip()
            or _PROTECTED.search(sentence) or not (sentence[0].isupper() or sentence[0].isdigit())
            or any(t in (".", "?", "!") for t in words[:-1]) or words[-1] == "?"):
        return SyntaxAnalysis(single, single, single)
    folder = model_dir or os.environ.get("WASSERMARK_UDPIPE")
    if not folder:
        raise RuntimeError("Set WASSERMARK_UDPIPE to a directory with the local UDPipe 2.5 models")
    parser = _load(language, Path(folder).resolve())
    tree = parser.parse(words)
    raw = _proposals(sentence, tree, language)
    proposed = tuple(sorted(raw))
    equivalent = [sentence]
    options = [sentence]
    for text, order in raw.items():
        if text == sentence:
            continue
        parsed = parser.parse(tuple(_TOKEN.findall(text)))
        if _same_tree(tree, parsed, order):
            equivalent.append(text)
            if tuple(sorted(_proposals(text, parsed, language))) == proposed:
                options.append(text)
    return SyntaxAnalysis(proposed, tuple(sorted(equivalent)), tuple(sorted(options)))


def syntax_options(sentence: str, language: str = "ru", *, model_dir: str | Path | None = None) -> tuple[str, ...]:
    """Canonical sorted class, including the input. A singleton carries no bits."""
    return analyze_syntax(sentence, language, model_dir=model_dir).options


# The sender can also use directed edits when the reader observes word order
# directly. These are deliberately separate from the canonical classes above.
@dataclass(frozen=True)
class SyntaxEdit:
    text: str
    kind: str
    cost: float


@dataclass(frozen=True)
class _Inflection:
    word: str
    verb: int
    role: str


@lru_cache(maxsize=1)
def _morphology():
    try:
        from pymorphy3 import MorphAnalyzer
    except ImportError as exc:
        raise RuntimeError("Russian relative clauses need pymorphy3==2.0.6") from exc
    return MorphAnalyzer()


def _agreement(noun: _Node):
    tags = dict(part.split("=", 1) for part in noun.feats.split("|") if "=" in part)
    case = {"Gen": "gent", "Dat": "datv", "Acc": "accs", "Nom": "nomn",
            "Ins": "ablt", "Loc": "loct"}.get(tags.get("Case"))
    if not case:
        return None
    if tags.get("Number") == "Plur":
        number = {"plur"}
    elif tags.get("Number") == "Sing" and tags.get("Gender") in ("Masc", "Fem", "Neut"):
        number = {"sing", {"Masc": "masc", "Fem": "femn", "Neut": "neut"}[tags["Gender"]]}
    else:
        return None
    modifiers = {case}
    if case == "accs" and ("plur" in number or "masc" in number):
        if tags.get("Animacy") not in ("Anim", "Inan"):
            return None
        modifiers.add(tags["Animacy"].lower())
    return number, modifiers


def _inflect(word: str, original: set[str], target: set[str]) -> str | None:
    """Require one agreeing form of the same morphological lexeme."""
    forms = set()
    for parsed in _morphology().parse(word):
        if original <= parsed.tag.grammemes and parsed.is_known:
            alt = parsed.inflect(target)
            if alt and target <= alt.tag.grammemes and parsed.normal_form == alt.normal_form:
                # Dictionaries can over-mark ё in participial stems. Preserve
                # an unmarked spelling when the source verb used no ё.
                forms.add(alt.word if "ё" in word.lower() else alt.word.replace("ё", "е"))
    return forms.pop() if len(forms) == 1 else None


def _relatives(tree: _Tree):
    """Past-tense subject relatives only. Never change an object relative."""
    identity = tuple(range(len(tree)))
    for i, t in enumerate(tree):
        if (t.pos != "VERB" or t.rel not in ("acl", "acl:relcl") or "Tense=Past" not in t.feats
                or t.head < 0 or t.head >= i or tree[t.head].pos not in ("NOUN", "PROPN")):
            continue
        if any(n.head == i and n.rel in ("conj", "cc", "mark", "aux", "aux:pass") for n in tree):
            continue
        if not (agreement := _agreement(tree[t.head])):
            continue
        number, modifiers = agreement
        form = None
        if (t.rel == "acl:relcl" and i >= 2 and tree[i - 2].word == ","
                and tree[i - 1].head == i and tree[i - 1].rel == "nsubj"
                and tree[i - 1].lemma == "который" and "Case=Nom" in tree[i - 1].feats
                and "VerbForm=Fin" in t.feats):
            form = _inflect(t.word, {"VERB", "past", "indc"} | number,
                            {"PRTF", "past", "actv"} | number | modifiers)
            if form:
                yield 0.8, "participle", identity[:i-1] + (_Inflection(form, i, "acl"),) + identity[i+1:]
        elif (t.rel == "acl" and i and tree[i-1].word == "," and "VerbForm=Part" in t.feats
              and "Variant=Short" not in t.feats and i+1 < len(tree) and tree[i+1].pos != "PUNCT"):
            pronoun = _inflect("который", {"ADJF", "nomn"}, {"ADJF", "nomn"} | number)
            if not pronoun:
                continue
            inserted = (_Inflection(pronoun, i, "nsubj"),)
            if "Voice=Pass" in t.feats:
                aux = _inflect("был", {"VERB", "past"}, {"VERB", "past"} | number)
                if not aux:
                    continue
                inserted += (_Inflection(aux, i, "aux"),)
                form = _inflect(t.word, {"PRTF", "past", "pssv", "perf"} | number | modifiers,
                                {"PRTS", "past", "pssv"} | number)
            else:
                form = _inflect(t.word, {"PRTF", "past", "actv"} | number | modifiers,
                                {"VERB", "past", "indc"} | number)
            if form:
                yield 0.8, "relative", identity[:i] + inserted + (_Inflection(form, i, "acl:relcl"),) + identity[i+1:]


_Edit = tuple[int | str | _Inflection, ...]
_TEMPORAL = re.compile(
    r"(?:сегодня|вчера|завтра|позавчера|послезавтра|утром|вечером|дн[её]м|ночью|"
    r"весной|зимой|осенью|летом|ранее|позднее|позже|вскоре|впоследствии|тогда|"
    r"изначально|однажды|теперь|сейчас|накануне|здесь|там|тут|"
    r"today|yesterday|tomorrow|recently|later|earlier|now|then|previously)", re.I,
)
_HAZARD = re.compile(r"[<>/@\\_\t\r\n]|^[-—–]|[^\S ]|  ")
_QUOTES = re.compile(r"""[\[\]{}()«»"“”„‘’]""")


def _phrase(tree: _Tree, i: int, language: str) -> _Index:
    n = tree[i]
    if n.rel not in ("obl", "obl:tmod", "advmod"):
        return ()
    ids = _subtree(tree, i)
    if not ids or len(ids) > 9:
        return ()
    if len(ids) == 1 and _TEMPORAL.fullmatch(n.word):
        return ids
    if n.rel == "advmod" or any(
        tree[j].pos == "PRON" or tree[j].lemma in ("который", "чей", "какой", "что", "who", "which")
        or tree[j].pos in ("PUNCT", "CCONJ", "SCONJ", "PART", "VERB", "AUX", "SYM", "X")
        or tree[j].rel in ("appos", "conj") for j in ids
    ):
        return ()
    first = tree[ids[0]]
    if first.pos == "ADP" and first.rel == "case" and first.head == i:
        prep = first.word.casefold()
        if language == "en":
            if prep in ("in", "on", "at", "near", "during", "before", "after", "throughout", "since"):
                return ids
        elif (prep in ("после", "до", "возле", "около", "перед", "под", "среди", "при", "из-за")
              or (prep in ("в", "во", "на") and "Case=Loc" in n.feats)
              or (prep in ("в", "во", "с", "со", "к", "за", "через")
                  and not any(tree[j].pos == "ADP" for j in ids[1:])
                  and any(tree[j].pos == "NUM" or tree[j].word.isdecimal() for j in ids))):
            return ids
    if n.rel == "obl:tmod":
        return ids
    return ()


def _predicate(tree: _Tree, i: int) -> _Index:
    aux = tuple(j for j, t in enumerate(tree) if t.head == i and t.rel in ("aux", "aux:pass", "cop"))
    if ("Variant=Short" in tree[i].feats and "Voice=Pass" in tree[i].feats
            or any("VerbForm=Fin" in tree[j].feats for j in (*aux, i))):
        return tuple(sorted((*aux, i)))
    return ()


def _subject(tree: _Tree, v: int) -> _Index:
    heads = [j for j, t in enumerate(tree) if t.head == v and t.rel in ("nsubj", "nsubj:pass")]
    if len(heads) != 1:
        return ()
    ids = _subtree(tree, heads[0])
    if not ids or len(ids) > 12:
        return ()
    if any(tree[j].pos in ("PUNCT", "CCONJ", "PART", "VERB", "AUX", "SCONJ") for j in ids):
        return ()
    return ids


def _place(size: int, ids: _Index, destination: int, *, drop: _Index = (), comma=False) -> _Edit:
    """Move ids immediately before the *old* index destination."""
    removed = set(ids + drop)
    prefix = tuple(i for i in range(destination) if i not in removed)
    suffix = tuple(i for i in range(destination, size) if i not in removed)
    return prefix + ids + ((",",) if comma else ()) + suffix


def _complementizers(tree: _Tree):
    """Only finite declarative complement clauses with a lexical subject."""
    identity = tuple(range(len(tree)))
    for i, t in enumerate(tree):
        if t.rel != "ccomp" or t.head < 0 or tree[t.head].pos != "VERB":
            continue
        subject = _subject(tree, i)
        pred = _predicate(tree, i)
        if not subject or not pred or not t.head < subject[0] <= subject[-1] < pred[0]:
            continue
        first = subject[0]
        # A proposed "the ADJ NOUN" subject can hide a noun followed by
        # an unmarked clause ("the potential governments may lose ...").
        if tree[first].pos == "DET" and any(tree[j].pos == "ADJ" for j in subject):
            continue
        if tree[first].word.casefold() in ("that", "there", "what", "who", "which", "whether"):
            continue
        if first == t.head + 2 and tree[first - 1].head == i and tree[first - 1].rel == "mark":
            if tree[first - 1].word == "that" and not any(
                tree[j].word.isupper() and len(tree[j].word) > 1 for j in subject
            ):
                yield 0.3, "omit-that", identity[:first - 1] + identity[first:]
        elif first == t.head + 1 and not any(n.head == i and n.rel == "mark" for n in tree):
            yield 0.3, "insert-that", identity[:first] + ("that",) + identity[first:]


def _attributions(tree: _Tree, v: int, subject: _Index, language: str):
    """'According to X, S ...' to 'S, according to X, ...' and back."""
    if not subject or tree[v].rel != "root" or subject[-1] >= v:
        return
    initial = subject[0] != 0
    start = 0 if initial else subject[-1] + 2
    if start >= v or (not initial and tree[start - 1].word != ","):
        return
    if tree[start].word.casefold() not in (("согласно", "по") if language == "ru" else ("according",)):
        return
    end = next((j for j in range(start, v) if tree[j].word == ","), None)
    if end is None or not 2 <= end - start <= 10 or (initial and end != subject[0] - 1):
        return
    head = tree[start].head
    if (not start < head < end or tree[head].head != v
            or tree[head].rel not in ("parataxis", "obl", "advmod")):
        return
    if any(tree[j].pos in ("PART", "VERB", "AUX", "PUNCT") for j in range(start, end)):
        return
    phrase = tuple(range(start, end))
    if initial:
        yield 1.0, "source-medial", subject + (",",) + phrase + (end,) + tuple(range(subject[-1]+1, len(tree)))
    else:
        yield 0.8, "source-initial", phrase + (end,) + subject + tuple(range(end + 1, len(tree)))


def _inside_clause(tree: _Tree, left: int, right: int, pred: _Index) -> bool:
    for i in range(left, right):
        t = tree[i]
        if (t.pos in ("PUNCT", "PART", "CCONJ", "SCONJ", "SYM")
                or (t.pos in ("VERB", "AUX") and i not in pred)
                or _SCOPE.search(t.word) or "Polarity=Neg" in t.feats):
            return False
    return True


def _move_frames(tree: _Tree, v: int, pred: _Index, subject: _Index, language: str):
    """Restrict the move to the predicate's immediate neighbourhood."""
    n = len(tree)
    last = n - 1 if tree[-1].word in (".", "!") else n
    for i, child in enumerate(tree):
        if child.head != v:
            continue
        group = _phrase(tree, i, language)
        if not group:
            continue
        a, b = group[0], group[-1] + 1
        if a < v < b:
            continue
        # Do not detach either half of a duration + reference event.
        if (a and tree[a-1].pos in ("NOUN", "NUM") and tree[a].word.casefold() in ("после", "до")
                and tree[a-1].rel == "obl"):
            continue
        if (b < len(tree) and tree[b].word.casefold() in ("после", "до")
                and any(tree[j].pos == "NUM" for j in group)):
            continue
        comma = b < n and tree[b].word == "," and language == "en" and a == 0
        if not _inside_clause(tree, min(a, pred[0]), max(b, pred[-1] + 1), pred) and not comma:
            continue
        if language == "en":
            if (not subject or tree[v].rel != "root" or subject[-1] >= pred[0]
                    or not _inside_clause(tree, subject[0], last, pred)):
                continue
            if a == 0 and b + comma == subject[0] and pred[-1] < last:
                yield 0.7, "frame-final", _place(n, group, last, drop=(b,) if comma else ())
            elif (subject[0] == 0 and b == last and a > pred[-1]
                  and not (a == v + 1 and tree[v].lemma in ("say", "tell", "report", "announce"))):
                yield 0.7, "frame-initial", _place(n, group, 0, comma=True)
            continue
        if subject and subject[-1] < pred[0]:
            if b == subject[0] and subject[-1] + 1 < n:
                if pred[-1] + 1 < last and tree[pred[-1] + 1].pos != "PUNCT":
                    yield 0.7, "frame-medial", _place(n, group, subject[-1] + 1)
            elif (a > subject[-1] and _inside_clause(tree, subject[0], b, pred)
                  and tree[v].rel != "acl:relcl"
                  and not (subject[0] and tree[subject[0] - 1].word == ",")
                  and not (b < len(tree) - 1 and tree[b+1].word.casefold() == "когда")
                  and (b == pred[0] or a > pred[-1] + 1
                       or (a == pred[-1] + 1 and (b < last and tree[b].pos not in ("CCONJ", "PUNCT")
                           or len(pred) > 1)))):
                yield 0.6, "frame-initial", _place(n, group, subject[0])
                if a > pred[-1] + 1:
                    yield 0.9, "frame-medial", _place(n, group, subject[-1] + 1)
        if a < pred[0] and _inside_clause(tree, a, last, pred):
            relative = tree[v].rel == "acl:relcl"
            if subject and ((subject[-1] < pred[0] and len(group) > 1 and not relative)
                            or (relative and a > subject[-1])):
                yield 0.8, "frame-final", _place(n, group, last)
        elif (a > pred[-1] and not subject and tree[v].rel == "root" and pred[0] == 0
              and tree[a].word.casefold() in ("в", "во", "на", "после")):
            yield 0.9, "frame-initial", _place(n, group, 0)
        # Reordering a pair of neighbouring frames leaves the predicate intact.
        for j, other in enumerate(tree):
            if other.head == v and (second := _phrase(tree, j, language)) and second[0] == b:
                yield 0.6, "frames-swap", _place(n, second, a)


def _inversions(tree: _Tree, v: int, pred: _Index, subject: _Index):
    if (not subject or len(subject) > 8 or pred[-1] - pred[0] + 1 != len(pred)
            or any(t.head == v and t.rel in ("obj", "iobj", "xcomp", "ccomp") for t in tree)
            or not any(tree[j].head == v and "Case=Nom" in tree[j].feats
                       and tree[j].pos in ("NOUN", "PROPN") for j in subject)):
        return
    if not (subject[-1] + 1 == pred[0] or pred[-1] + 1 == subject[0]):
        return
    for i, t in enumerate(tree):
        if t.head != v or not (group := _phrase(tree, i, "ru")):
            continue
        first, last = min(subject[0], pred[0]), max(subject[-1], pred[-1])
        a, b = group[0], group[-1]
        if not _inside_clause(tree, min(first, a), max(last, b) + 1, pred):
            continue
        if not (b + 1 == first or a == last + 1):
            continue
        left, right = min(a, first), max(b, last) + 1
        prefix, suffix = tuple(range(left)), tuple(range(right, len(tree)))
        if left and tree[left - 1].pos not in ("PUNCT", "CCONJ", "SCONJ"):
            continue
        if right < len(tree) and tree[right].pos != "PUNCT":
            continue
        if subject[0] > pred[-1]:
            yield 0.8, "subject-first", prefix + subject + pred + group + suffix
        else:
            yield 0.9, "frame-predicate-subject", prefix + group + pred + subject + suffix


def _without_gender(n: _Node):
    return tuple(part for part in n.feats.split("|") if not part.startswith("Gender="))


def _coordinates(tree: _Tree, language: str):
    """Exchange bare paired nouns/adjectives. Avoid numbers and paired slots."""
    if any(n.pos == "NUM" or n.word.casefold() in (
        "respectively", "sequentially", "consecutively", "chronologically", "соответственно",
        "последовательно", "поочерёдно", "поочередно", "сначала", "затем", "потом", "подряд",
    ) or _SCOPE.search(n.word) for n in tree if n.word.casefold() not in ("или", "or")):
        return
    if sum(t.pos == "CCONJ" for t in tree) != 1:
        return
    for j in range(1, len(tree) - 1):
        conjunction = tree[j]
        if (conjunction.rel != "cc" or conjunction.head != j+1
                or conjunction.word.casefold() not in ("и", "или", "and", "or")):
            continue
        x, y = tree[j-1], tree[j+1]
        if (y.rel != "conj" or y.head != j-1 or x.pos != y.pos or x.pos not in ("NOUN", "PROPN", "ADJ")
                or x.rel not in ("obl", "nmod", "obj", "nsubj", "nsubj:pass", "amod")
                or not x.word.isalpha() or not y.word.isalpha()):
            continue
        # Gender may differ across bare nouns. Preserve case, number and
        # animacy, and require full agreement for adjectival coordination.
        if x.feats != y.feats and (x.pos != "NOUN" or _without_gender(x) != _without_gender(y)):
            continue
        if x.pos == "PROPN" and not (j > 1 and tree[j-2].word.casefold() in ("между", "between")):
            continue
        if x.pos == "NOUN" and any(w.lower().endswith(("ing", "tion", "ment", "ние", "ния", "ции"))
                                   or w != w.lower() for w in (x.word, y.word)):
            continue
        if any((n.head == j-1 and i != j+1 and n.rel not in ("case", "det"))
               or (n.head == j+1 and i != j) for i, n in enumerate(tree)):
            continue
        if any(n.head == j-1 and n.rel == "det" and n.word.lower() != "the" for n in tree):
            continue
        if language == "ru" and "Case=" not in x.feats:
            continue
        identity = tuple(range(len(tree)))
        yield 1.2, "coordinate", identity[:j-1] + (j+1, j, j-1) + identity[j+2:]


def _adverbs(tree: _Tree, v: int, pred: _Index, language: str):
    """Reposition one non-negating predicate modifier inside the verb phrase."""
    for i, n in enumerate(tree):
        if (n.head != v or n.rel != "advmod" or n.pos != "ADV"
                or _subtree(tree, i) != (i,) or i == 0):
            continue
        if len(pred) > 1:
            aux = pred[0]
            if (v == aux or tree[aux].pos != "AUX" or abs(aux-i) != 1
                    or any(t.head == v and (t.pos == "PART" or "Polarity=Neg" in t.feats) for t in tree)):
                continue
            if language == "en" and tree[aux].lemma == "be" and i > aux:
                continue
            if (n.word.casefold() in ("также", "уже", "also", "now", "later", "recently", "already")
                    or _TEMPORAL.fullmatch(n.word)):
                yield 0.6, "aux-adverb", _place(len(tree), (i,), aux if i > aux else aux+1)
        if (language == "ru" and i == v + 1 and n.word.casefold().endswith("о")
                and not _SCOPE.search(n.word) and tree[v].pos == "VERB"):
            end = max(i, v) + 1
            if (end == len(tree) or tree[end].pos == "PUNCT") and not any(
                t.head == v and t.pos == "PART" for t in tree
            ):
                yield 1.0, "verb-adverb", _place(len(tree), (i,), v)


def _edits(tree: _Tree, language: str):
    yield from _coordinates(tree, language)
    if language == "en":
        yield from _complementizers(tree)
    else:
        yield from _relatives(tree)
    for v, t in enumerate(tree):
        if t.rel not in ("root", "ccomp", "conj", "advcl", "acl:relcl", "parataxis"):
            continue
        pred = _predicate(tree, v)
        if not pred:
            continue
        subject = _subject(tree, v)
        yield from _adverbs(tree, v, pred, language)
        # A sentence-initial frame may govern both coordinated predicates.
        if any(n.head == v and n.rel == "conj" and n.pos in ("VERB", "AUX") for n in tree):
            continue
        yield from _attributions(tree, v, subject, language)
        yield from _move_frames(tree, v, pred, subject, language)
        if language == "ru":
            yield from _inversions(tree, v, pred, subject)


def _changed(order: _Edit, size: int) -> tuple[int, int]:
    left = 0
    while left < min(size, len(order)) and order[left] == left:
        left += 1
    right = size
    while right > left and right - size + len(order) > left and order[right - size - 1] == right - 1:
        right -= 1
    return left, right


def _spell(tree: _Tree, spans: tuple[re.Match, ...], order: _Edit) -> str:
    """Preserve spacing outside the actual edit, including nested quotes."""
    source = spans[0].string
    pieces = []
    previous = None
    for j, i in enumerate(order):
        if isinstance(i, int):
            n = tree[i]
            w = n.word
            if i == 0 and j != 0 and not (
                n.pos == "PROPN" or (n.named and n.pos == "NOUN") or (len(w) > 1 and w.isupper()) or w == "I"
                or (w.istitle() and tree[1].word.istitle() and n.pos == "ADJ" and tree[1].pos == "PROPN")
            ):
                w = w[:1].lower() + w[1:]
        else:
            w = i.word if isinstance(i, _Inflection) else i
        if not j:
            w = w[:1].upper() + w[1:]
        elif isinstance(i, int) and isinstance(previous, int) and previous + 1 == i:
            pieces.append(source[spans[previous].end():spans[i].start()])
        elif w not in (",", ".", ";", ":", "!", "?", "…", "»", ")"):
            pieces.append(" ")
        pieces.append(w)
        previous = i
    return "".join(pieces)


def _aligned(tree: _Tree, parsed: _Tree, order: _Edit, *, coordination: bool = False) -> bool:
    if len(parsed) != len(order):
        return False
    mapping = tuple(i.verb if isinstance(i, _Inflection) and i.role.startswith("acl") else i for i in order)
    indices = [i for i in mapping if isinstance(i, int)]
    if len(indices) != len(set(indices)):
        return False
    for i in set(range(len(tree))) - set(indices):
        if not (tree[i].word == "," or tree[i].word == "that" and tree[i].rel == "mark"
                or tree[i].lemma == "который" and tree[i].rel == "nsubj"
                and any(isinstance(k, _Inflection) and k.verb == tree[i].head and k.role == "acl" for k in order)):
            return False
    for j, (t, i) in enumerate(zip(parsed, order, strict=True)):
        if isinstance(i, _Inflection):
            if t.word != i.word or t.head < 0:
                return False
            if i.role.startswith("acl"):
                if (t.pos != "VERB" or t.rel != i.role or tree[i.verb].head != mapping[t.head]
                        or "Tense=Past" not in t.feats):
                    return False
            elif t.rel.split(":")[0] != i.role or mapping[t.head] != i.verb:
                return False
            continue
        if isinstance(i, str):
            if t.word != i:
                return False
            if i == "that":
                if t.rel != "mark" or t.head < 0 or parsed[t.head].rel != "ccomp":
                    return False
            elif i != "," or t.rel != "punct":
                return False
            continue
        old = tree[i]
        if old.word.casefold() != t.word.casefold():
            return False
        if old.pos != t.pos and not (
            {old.pos, t.pos} == {"NOUN", "PROPN"} and old.word == t.word and t.word.istitle()
        ):
            return False
        if old.feats != t.feats:
            return False
        if coordination:
            # UD attaches the second member to the first, whichever comes first.
            if (tree[j].head, tree[j].rel) != (t.head, t.rel):
                return False
        else:
            head = -1 if t.head < 0 else mapping[t.head]
            if t.pos != "PUNCT" and (old.head != head or old.rel != t.rel):
                return False
    return True


def syntax_edits(sentence: str, language: str = "ru", *, model_dir: str | Path | None = None) -> tuple[SyntaxEdit, ...]:
    """Rank directed candidates. The reader need not reproduce this list."""
    if language not in _MODELS:
        raise ValueError("language must be 'ru' or 'en'")
    spans = tuple(_TOKEN.finditer(sentence))
    words = tuple(s.group() for s in spans)
    if (not 4 <= len(words) <= 80 or len(sentence) > 1024 or sentence != sentence.strip()
            or _HAZARD.search(sentence) or not (sentence[0].isupper() or sentence[0].isdigit())
            or words[-1] == "?"):
        return ()
    quotes = [i for i, w in enumerate(words) if _QUOTES.fullmatch(w)]
    if len(quotes) % 2:
        return ()
    if any(t in (".", "?", "!") and not (quotes and quotes[0] < j < quotes[-1])
           for j, t in enumerate(words[:-1])):
        return ()
    folder = model_dir or os.environ.get("WASSERMARK_UDPIPE")
    if not folder:
        raise RuntimeError("Set WASSERMARK_UDPIPE to a directory with the local UDPipe 2.5 models")
    parser = _load(language, Path(folder).resolve())
    tree = parser.parse(words)
    if not tree:
        return ()
    edits = {}
    for prior, kind, order in _edits(tree, language):
        left, right = _changed(order, len(tree))
        if quotes and not (right <= quotes[0] or left > quotes[-1]):
            continue
        value = _spell(tree, spans, order)
        if (value == sentence or re.findall(r"\d+", value) != re.findall(r"\d+", sentence)
                or re.findall(r"\w+", value.casefold()) == re.findall(r"\w+", sentence.casefold())):
            continue
        cost = prior + (right - left) / 100
        if kind == "frame-initial" and isinstance(order[0], int):
            # Prefer explicit dates and cause markers over less mobile obliques.
            if tree[order[0]].word.casefold() == "из-за" or any(
                tree[k].word.isdigit() for k in order[:3] if isinstance(k, int)
            ):
                cost -= 0.1
        if value not in edits or edits[value][0] > cost:
            edits[value] = (cost, kind, order)
    ranked = []
    for value, (cost, kind, order) in sorted(edits.items(), key=lambda item: (item[1][0], item[0]))[:24]:
        if _aligned(tree, parser.parse(tuple(_TOKEN.findall(value))), order, coordination=kind == "coordinate"):
            ranked.append(SyntaxEdit(value, kind, round(cost, 3)))
    return tuple(ranked)


def syntax_candidates(sentence: str, language: str = "ru", *, model_dir: str | Path | None = None) -> tuple[str, ...]:
    """Alternative sentences, nearest low-risk proposals first, without input."""
    return tuple(edit.text for edit in syntax_edits(sentence, language, model_dir=model_dir))
