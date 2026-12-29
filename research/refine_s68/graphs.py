"""Public S68 controls. Only aggregate counts and digests leave this program."""
from __future__ import annotations

import argparse
from array import array
import gc
import hashlib
from functools import lru_cache
import json
from pathlib import Path
import resource
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from research.pivot_overlap.variance import moments
from research.transfer_s66.corpus import datasets
from research.word_pivots.controls import inputs, HALF
from wassermark.lexical_pivot import Lexicon
from wassermark.prose_generate import vocabulary
from wassermark.wordcode import words, MIN_WORDS

HERE = Path(__file__).parent
SIGNATURES = {
    "ru": "e598a858cd5e3df3fc8cc05fddea3ac503db31689e7a0360ac7b30fcf0d00df9",
    "en": "1c4443b671c599b3fd8d16fa9ab281582dcf0ecc9f66bafbb526b1d209830d0d",
}
SCOPES = ("H", "mask", "triple", "split", "first")
NAMES = (*SCOPES, "max_lower", "max_upper")
CONTEXT = 1 << 21


def frequent(base, lang):
    data = (base / (lang + "_list.json")).read_bytes()
    if hashlib.sha256(data).hexdigest() != SIGNATURES[lang]:
        raise ValueError("S53 frequent list changed")
    return set(map(tuple, json.loads(data)))


def sources(base, controls, lang, names=None):
    """Reuse S66 selection, including its order of excluding previous texts."""
    meta = json.loads((HERE.parent/"transfer_s66"/(lang+".json")).read_bytes())
    for name, rows, info in datasets(base, controls, lang):
        if name.startswith("fit_"):
            continue
        if names and name not in names:
            continue
        before = meta["meta"]["corpus"]["parts"][name]
        if len(rows) != 4096 or any(value != before[key] for key, value in info.items()):
            raise ValueError("S66 selection mismatch")
        yield name, rows, info
    for name, rows in inputs(controls, lang):
        if names and name not in names:
            continue
        part = rows[HALF[lang]:]
        if len(part) != HALF[lang]:
            raise ValueError("wrong S53 split")
        yield name, part, dict(n=len(part))


class Occurrences:
    """One integer triple per occurrence. Initially retain all duplicates."""

    def __init__(self, documents, head, common):
        vocabulary = {}
        pairs, contexts, select, counts = array("q"), array("i"), array("b"), [0]
        for doc in documents:
            t = words(doc)
            if len(t) < MIN_WORDS:
                raise ValueError("unexpected short control")
            before = 1  # 0 = coarse, 1 = BOS
            for a, b in zip(t, t[1:]):
                i, h = vocabulary.setdefault(a, len(vocabulary) + 2), head(b)
                if i >= CONTEXT or not 0 <= h < 1 << 18:
                    raise ValueError("unexpected vocabulary size")
                pairs.append(i << 18 | h)
                contexts.append(before)
                select.append((a, h) in common)
                before = i
            counts.append(len(pairs))
        self.terms = ["", "#", *vocabulary]
        self.n = len(documents)
        self.row = np.repeat(np.arange(self.n, dtype=np.int32), np.diff(counts))
        self.group = np.array(pairs, np.int64) << 21
        self.left = np.array(contexts, np.int32)
        self.hot = np.array(select, bool)
        self.split = self.group | np.where(self.hot, self.left, 0)
        # Within each original (row,g) mark first occurrence without reordering.
        _, labs = np.unique(self.group, return_inverse=True)
        self.codes = labs.ravel() * self.n + self.row
        _, first, rev = np.unique(self.codes, return_index=True, return_inverse=True)
        self.first = first
        self.origin = rev.ravel()

    def max_labels(self, bound):
        """One synthetic label per old group. Only multiply occurring groups
        need a new relation. Equality implies identical sets for the lower bound,
        and any shared context implies equality for the upper bound.
        """
        _, cols = np.unique(self.split, return_inverse=True)
        cols = cols.ravel()
        refs = cols[self.first]
        if bound == "max_upper":
            n = int(cols.max()) + 1
            lhs = refs[self.origin]
            use = lhs != cols
            if not np.any(use):
                return refs
            graph = csr_matrix((np.ones(int(use.sum()), np.int32), (lhs[use], cols[use])),
                               shape=(n, n))
            graph.data.fill(1)
            _, ids = connected_components(graph, directed=False)
            return ids[refs]
        if bound != "max_lower":
            raise ValueError("unknown bound")
        differing = np.flatnonzero(cols != refs[self.origin])
        other = {}
        for j in differing:
            k = self.origin[j]
            other.setdefault(k, {int(refs[k])}).add(int(cols[j]))
        base = int(cols.max()) + 1
        table = {}
        for k, members in other.items():
            label = tuple(sorted(members))
            refs[k] = table.setdefault(label, base + len(table))
        return refs

    def matrix(self, rule):
        row = self.row
        if rule == "H":
            label = self.group
        elif rule == "mask":
            label, row = self.group[~self.hot], row[~self.hot]
        elif rule == "triple":
            label = self.group | self.left
        elif rule == "split":
            label = self.split
        elif rule == "first":
            label, row = self.split[self.first], row[self.first]
        elif rule in ("max_upper", "max_lower"):
            label, row = self.max_labels(rule), row[self.first]
        else:
            raise ValueError("unknown method")
        ids, codes = np.unique(label, return_inverse=True)
        x = csr_matrix((np.ones(len(row), np.int32), (row, codes.ravel())), shape=(self.n, len(ids)))
        x.data.fill(1)
        if not x.has_canonical_format:
            raise ValueError("duplicate incidence in document")
        if rule in ("first", "max_lower", "max_upper") and x.nnz != len(self.first):
            raise ValueError("context refinement unexpectedly changed the number of groups")
        return x


def compare(row, ref):
    for key in ("n", "size", "unique", "pairs", "incidence", "different_triples"):
        if row[key] != ref[key]:
            raise ValueError(f"S53 mismatch in {key}")
    for law, old in zip(row["laws"], ref["laws"], strict=True):
        if not np.isclose(law["sd"], old["sd"], atol=1e-12, rtol=0):
            raise ValueError("S53 SD mismatch")


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def run(archive, controls, lists, lang, tokenizer, out, *, names=None):
    lex = Lexicon(vocabulary(tokenizer))
    head = lru_cache(maxsize=131072)(lambda t: lex.path(t)[0])
    common = frequent(lists, lang)
    prior = json.loads((HERE.parent/"pivot_overlap"/(lang+".json")).read_bytes())["summary"]
    rows = json.loads(out.read_bytes()) if out.exists() else {}
    for name, docs, meta in sources(archive, controls, lang, names):
        start = time.process_time()
        label = f"{lang}-{name}"
        old = rows.setdefault(label, dict(meta=meta, methods={}))
        if old['meta'] != meta:
            raise ValueError("corpus changed during resume")
        methods = old['methods']
        if all(r in methods for r in NAMES):
            continue
        occ = Occurrences(docs, head, common)
        old.update(heads=len(occ.row), selected=int(occ.hot.sum()),
                   documents_with_selected=int(len(np.unique(occ.row[occ.hot]))))
        for rule in NAMES:
            if rule in methods:
                continue
            x = occ.matrix(rule)
            row = moments(x)
            if name in prior and rule in ("H", "mask"):
                compare(row, prior[name][rule])
            methods[rule] = row
            print(label, rule, x.nnz, [round(l["sd"]*100, 5) for l in row["laws"]],
                  round(time.process_time()-start, 2),
                  resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)
            save(out, rows)
            del x
            gc.collect()
        for j in (0, 1):
            sd = {k:v["laws"][j]["sd"] for k, v in methods.items()}
            if sd["max_upper"] > sd["H"] + 1e-10 or sd["first"] > sd["max_upper"] + 1e-10 or sd["max_lower"] > sd["max_upper"] + 1e-10:
                raise ValueError("non-monotone pair comparisons")
        del occ
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("controls", type=Path)
    cli.add_argument("lists", type=Path)
    cli.add_argument("lang", choices=("ru", "en"))
    cli.add_argument("tokenizer", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--names", nargs="+")
    run(**vars(cli.parse_args()))
