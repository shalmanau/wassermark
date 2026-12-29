"""Research-only Russian phrase classes with deterministic dependency re-analysis.

The parser is for proposals and rejection. It does not certify semantics.
Instantiate for one document at a time. No disk cache or model downloads.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import permutations, product
import math
from pathlib import Path
import re

from wassermark.prose_variants import (
    Slot, VariantError, _BLOCK, _RISK, _visible, _upper, _lower, collect as lexical,
)

DIGEST = '16894d425ee328ace668a9d2f7ea5ff945468247d146333e8688f9200fa114e2'
WORD = re.compile(r'(?:[А-ЯЁа-яё]+|\d+)(?: (?:[А-ЯЁа-яё]+|\d+))*')
FIELD = re.compile(r'[^.,:;!?…\n]+')
SCOPE = re.compile(
    r'\b(?:даже|именно|или|либо|тоже|просто|теперь|тогда же|также|ли|бы|же|разве|'
    r'ещё|еще|особенно|пока|только|может|будто|если|хотя|как|чтобы|потому|где|'
    r'котор\w*|чем|когда|почему|зачем|кто|что|несмотря|лишь|сначала|вместо|между)\b', re.I)
MAX_LEX = 64
MAX_PARTS = 5
ROLES = {'nsubj': 'S', 'obj': 'O', 'iobj': 'I', 'obl': 'A', 'advmod': 'A'}


def write(text, slots, digits):
    pieces = []
    pos = 0
    for s, d in zip(slots, digits, strict=True):
        pieces.extend((text[pos:s.start], s.variants[d]))
        pos = s.end
    return ''.join(pieces) + text[pos:]


def lex_slots(text):
    return [s for s in lexical(text) if all(WORD.fullmatch(t) for t in s.variants)]


def canon(text):
    slots = lex_slots(text)
    return write(text, slots, [0] * len(slots))


def variants(canonical):
    """Emit the first-level fibre only if all changed forms can find it."""
    slots = lex_slots(canonical)
    radices = tuple(len(s.variants) for s in slots)
    if any(s.current for s in slots) or math.prod(radices) > MAX_LEX:
        return ()
    values = []
    for digits in product(*map(range, radices)):
        alt = write(canonical, slots, digits)
        if alt == canonical or canon(alt) == canonical:
            values.append(alt)
    return values


@dataclass(frozen=True)
class Block:
    role: str
    # Each word, lemma, tag, morphological analysis, local parent and edge type.
    tree: tuple

    @property
    def surface(self):
        return " ".join(x[0] for x in self.tree)


def _tree(tokens, title):
    """Remove only positional indices of the independent root children."""
    roots = [i for i, t in enumerate(tokens) if t[5] == 'root']
    if len(roots) != 1:
        return None
    root = roots[0]
    if tokens[root][2] != 'VERB' or 'VerbForm=Fin' not in tokens[root][3]:
        return None
    heads = {root: 'V'}
    for i, (_, _, pos, case, parent, rel) in enumerate(tokens):
        if i != root and ('VerbForm=Fin' in case or rel in ('conj', 'advcl', 'parataxis', 'acl:relcl')):
            return None
        if parent == root and rel in ROLES:
            if rel == 'nsubj' and 'Case=Nom' not in case:
                return None
            if rel == 'obj' and 'Case=Acc' not in case:
                return None
            heads[i] = ROLES[rel]
    if not 3 <= len(heads) <= MAX_PARTS or list(heads.values()).count('S') != 1:
        return None
    groups = {i: [] for i in heads}
    for i in range(len(tokens)):
        j = i
        for _ in range(len(tokens)):
            if j in heads:
                groups[j].append(i)
                break
            j = tokens[j][4]
            if j < 0:
                return None
        else:
            return None
    blocks = []
    for j in sorted(heads):
        ids = groups[j]
        first = ids[0]
        if ids[-1] - first + 1 != len(ids):
            return None
        tree = []
        for i in ids:
            word, lemma, pos, feats, parent, rel = tokens[i]
            if i == 0 and title and pos != 'PROPN':
                word = _lower(word)
            if not (pos == 'PROPN' or word == word.lower()):
                return None
            if parent in ids:
                up = parent - first
            elif parent == root or i == root:
                up = -1
            else:
                return None
            tree.append((word, lemma, pos, feats, up, rel))
        blocks.append(Block(heads[j], tuple(tree)))
    return tuple(blocks)


def _render(blocks, title):
    joined = " ".join(x.surface for x in blocks)
    return _upper(joined) if title else joined


def _orders(blocks, expanded):
    """The admissible cohort must be a function of the unordered signature."""
    subjects = [b for b in blocks if b.role == 'S']
    pronoun = any(r[2] == 'PRON' for r in subjects[0].tree)
    for proposal in permutations(blocks):
        spine = ''.join(b.role for b in proposal if b.role != 'A')
        # Preserve relative argument order in the main comparison.
        if spine in ('SV', 'SVO', 'SVI', 'SVIO', 'SVOI'):
            yield proposal
        elif expanded:
            if spine == 'OSV':
                yield proposal
            elif spine in ('VS', 'OVS') and not pronoun:
                if spine == 'OVS' or proposal[0].role == 'A':
                    yield proposal


class Syntax:
    """One local parser. The reader uses only the submitted string."""

    def __init__(self, path: Path, expanded=False):
        from ufal.udpipe import Pipeline, Model

        path = Path(path)
        if path.is_dir():
            path /= 'russian-syntagrus.udpipe'
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != DIGEST:
                raise ValueError('Different SynTagRus weights')
        self.expanded = expanded
        self.model = Model.load(str(path))
        if not self.model:
            raise OSError('Cannot load SynTagRus')
        self.pipe = Pipeline(self.model, 'horizontal', Pipeline.DEFAULT, Pipeline.DEFAULT, 'conllu')
        self.calls = 0

    def parse(self, text, title):
        from ufal.udpipe import ProcessingError
        err = ProcessingError()
        self.calls += 1
        raw = self.pipe.process(text+' .', err)
        if err.occurred():
            raise ValueError(err.message)
        parsed = []
        for line in raw.splitlines():
            if not line or line.startswith('#'):
                continue
            t = line.split('\t')
            if not t[0].isdecimal():
                return None
            if int(t[0]) != len(parsed)+1:
                return None
            parsed.append((t[1], t[2].casefold(), t[3], t[5], int(t[6])-1, t[7]))
        if [x[0] for x in parsed] != text.split()+['.']:
            return None
        return _tree(parsed[:-1], title)

    def equivalent(self, text, title):
        if (not WORD.fullmatch(text) or not 3 <= len(text.split()) <= 26 or
                SCOPE.search(text) or _RISK.search(text)):
            return ()
        if not (blocks := self.parse(text, title)):
            return ()
        candidates = {_render(b, title): b for b in _orders(blocks, self.expanded)}
        if candidates.get(text) != blocks:
            return ()
        kept = []
        numbers = re.findall(r'\d+', text)
        names = [x[0] for b in blocks for x in b.tree if x[2] == 'PROPN']
        for cand, order in candidates.items():
            if re.findall(r'\d+', cand) != numbers:
                continue
            if [x[0] for b in order for x in b.tree if x[2] == 'PROPN'] != names:
                continue
            if cand == text or (canon(cand) == cand and not SCOPE.search(cand)
                                and self.parse(cand, title) == order):
                kept.append(cand)
        return tuple(sorted(kept))

    def local(self, text, title):
        """One field, including the verified inverse of each lexical form."""
        canonical = canon(text)
        if canon(canonical) == canonical:
            cores = self.equivalent(canonical, title)
            if len(cores) > 1:
                options = sorted({v for c in cores for v in variants(c)}, key=lambda s: (_visible(s), s))
                if (text in options and len(options) > 1
                    and len(set(map(_visible, options))) == len(options)):
                    return [Slot(0, len(text), tuple(options), 'syntax', options.index(text))]
        return lex_slots(text)

    def collect(self, text):
        masked = _BLOCK.sub(lambda m: '\uFFFD'*len(m.group()), text)
        found = []
        for span in FIELD.finditer(masked):
            t = span.group().strip()
            if not t or '\uFFFD' in t:
                continue
            start = span.start() + len(span.group()) - len(span.group().lstrip())
            before = masked[:start].rstrip()
            title = not before or before[-1] in '.!?…'
            for s in self.local(t, title):
                found.append(Slot(start+s.start, start+s.end, s.variants, s.family, s.current))
        return found

    def apply(self, text, digits):
        chosen = list(digits)
        slots = self.collect(text)
        if len(chosen) != len(slots) or any(
                type(d) is not int or not 0 <= d < len(s.variants) for s, d in zip(slots, chosen)):
            raise VariantError("Неверная последовательность редакций")
        ans = write(text, slots, chosen)
        back = self.collect(ans)
        if (len(slots) != len(back) or any(
                a.variants != b.variants or d != b.current
                for a, b, d in zip(slots, back, chosen))):
            raise VariantError("Синтаксические варианты не восстановлены")
        return ans
