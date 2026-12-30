"""Generate article-local nominal determiner edits for an S122 pilot."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
import os
from pathlib import Path
import re
import resource
import time

from wassermark.meaning_editor import _LOCKED, local_edit
from wassermark.meaning_syntax import _load, _TOKEN

from .data import documents, dump

RU = re.compile("[а-яё]+", re.I)
CASE = {"Nom":"nomn", "Gen":"gent", "Dat":"datv", "Acc":"accs", "Ins":"ablt", "Loc":"loct"}
GENDER = {"Fem":"femn", "Masc":"masc", "Neut":"neut"}
NUMBER = {"Sing":"sing", "Plur":"plur"}
# Before a vowel a change in the preposition may be necessary. Skip those cases.
PREPS = {"о", "обо", "во", "со", "ко", "изо", "ото", "обо", "надо", "подо", "передо"}
ARGUMENTS = {"nsubj", "nsubj:pass", "obj", "iobj", "obl", "nmod", "conj"}


@dataclass(frozen=True)
class Mention:
    sent: int
    token: int
    position: int
    case: str
    role: str
    dependents: tuple
    animacy: str
    barred: bool


@lru_cache(maxsize=2048)
def attrs(s):
    return dict(x.split("=", 1) for x in s.split("|") if "=" in x)


@lru_cache(maxsize=1)
def morph():
    import pymorphy3
    return pymorphy3.MorphAnalyzer()


def demonstrative(node):
    f = attrs(node.feats)
    case = CASE.get(f.get("Case"))
    number = NUMBER.get(f.get("Number"))
    sex = GENDER.get(f.get("Gender"))
    if not case or not number or (number == "sing" and not sex):
        return
    forms = [p for p in morph().parse(node.word)
             if p.tag.POS == "NOUN" and p.normal_form.replace("ё","е") == node.lemma.replace("ё","е")
             and p.tag.case == case and p.tag.number == number and p.tag.animacy == "inan"
             and (p.tag.gender == sex or number == "plur")
             and not p.tag.grammemes.intersection({"Name","Surn","Geox","Orgn","Abbr","Patr"})]
    if not forms:
        return
    tags = {case, number}
    if number == "sing":
        tags.add(sex)
    if case == "accs" and (number == "plur" or sex == "masc"):
        tags.add("inan")
    det = morph().parse("этот")[0].inflect(tags)
    if det is not None:
        return det.word


def reparse(tree, other, i):
    def align(j):
        return j + (j >= i)
    if not other or len(other) != len(tree)+1:
        return False, False
    det = other[i]
    if det.lemma != "этот" or det.rel != "det" or det.pos != "DET" or det.head != i+1:
        return False, False
    for cat in ("Gender", "Case", "Number"):
        if cat == "Gender" and "Number=Plur" in tree[i].feats:
            continue
        if attrs(det.feats).get(cat) != attrs(tree[i].feats).get(cat):
            return False, False
    def same(j):
        a,b = tree[j], other[align(j)]
        return ((a.pos, a.feats, a.rel, a.lemma, align(a.head))
                == (b.pos, b.feats, b.rel, b.lemma, b.head))
    return same(i), all(same(j) for j in range(len(tree)) if tree[j].pos != "PUNCT")


def scan(doc, parser):
    history = defaultdict(list)
    counts, records = Counter(), []
    position = 0
    for sent, (offset, source) in enumerate(doc.units):
        spans = tuple(_TOKEN.finditer(source))
        tree = parser.parse(tuple(s.group() for s in spans))
        locks = [m.span() for m in _LOCKED.finditer(source)]
        malformed = any(source.count(a) != source.count(b) for a,b in (("«","»"),("(",")"),("[","]"),("“","”")))
        malformed |= bool(source.count('"') % 2)
        malformed |= source.startswith(("—", "–", "-"))
        for i, node in enumerate(tree):
            position += node.pos != "PUNCT"
            if node.pos != "NOUN":
                continue
            counts["noun"] += 1
            f = attrs(node.feats)
            key = node.lemma, f.get("Number")
            a, b = spans[i].span()
            barred = malformed or any(lo < b and a < hi for lo,hi in locks)
            barred |= (not RU.fullmatch(node.word) or node.word.isupper()
                       or bool(i and not node.word.islower()) or node.named)
            deps = [(j, d) for j,d in enumerate(tree) if d.head == i and d.rel not in ("case","punct","cc")]
            dependent = tuple((d.rel,d.lemma) for _,d in deps)
            mention = Mention(sent, i, position, f.get("Case",""), node.rel,
                              dependent, f.get("Animacy",""), barred)
            prev = history[key]
            history[key] = prev + [mention]
            if not prev or not key[1]:
                continue
            counts["repeat"] += 1
            earlier = [x for x in prev if not x.barred and x.animacy == "Inan"]
            if barred or mention.animacy != "Inan" or not earlier:
                continue
            counts["inanimate"] += 1
            if (node.rel not in ARGUMENTS or (i and tree[i-1].word.casefold() in PREPS)
                    or any(j<i or d.pos in ("DET", "NUM") or d.rel in ("det", "nummod","flat","flat:name")
                           for j,d in deps)
                    or any(t.pos == "NUM" or any(c.isdigit() for c in t.word)
                           for t in tree[max(0,i-1):i+2])
                    or (i and tree[i-1].pos in ("DET", "ADJ"))):
                continue
            counts["free"] += 1
            if not deps:
                counts["leaf"] += 1
            det = demonstrative(node)
            if not det:
                continue
            token = node.word if i else node.word.lower()
            replacement = (det if i else det.capitalize()) + " " + token
            alt = source[:a] + replacement + source[b:]
            edit = local_edit(source, alt, offset, "anaphora-det", 2.0)
            if not edit:
                continue
            counts["candidate"] += 1
            other = parser.parse(tuple(_TOKEN.findall(alt)))
            compatible, strict = reparse(tree, other, i)
            counts["head"] += int(compatible)
            counts["stable"] += int(strict)
            antecedent = earlier[-1]
            records.append(dict(uid=f"{doc.name}/{sent}/{i}", doc=doc.name,
                                sentence=sent, token=i, edit=asdict(edit), lemma=node.lemma, role=node.rel,
                                number=key[1], case=f.get("Case"), deps=dependent, history=len(earlier),
                                previous=asdict(antecedent), distance=position-antecedent.position,
                                gap=sent-antecedent.sent, compatible=compatible, stable=strict))
    return counts, records


def pilot(paths, output):
    p = _load("ru", Path(os.environ["WASSERMARK_UDPIPE"]))
    start = time.process_time()
    rows, docs = [], []
    for doc in documents(paths):
        counts, records = scan(doc, p)
        print(doc.name, doc.words, dict(counts), flush=True)
        docs.append(dict(doc=doc.name, domain=doc.domain, words=doc.words, sentences=len(doc.units),
                         counts=dict(counts)))
        rows.extend(records)
    dump(output, dict(docs=docs, records=rows))
    print(len(rows), round(time.process_time()-start, 3),
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("inputs", type=Path, nargs="+")
    opt = cli.parse_args()
    pilot(opt.inputs, opt.output)
