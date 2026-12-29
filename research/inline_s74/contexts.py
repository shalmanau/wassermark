"""Find independent usages in the public training split. No corpus text is exported."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha1,sha256
from pathlib import Path
import urllib.request

from research.inline_s70.resources import _forms, _POS, normalize, parses
from research.prose_model.order import URL, BLOB


def get_corpus(path: Path | None) -> bytes:
    if path:
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(URL,timeout=120) as stream:
            data = stream.read(96*1024**2)
    digest = sha1(f"blob {len(data)}\0".encode(),usedforsecurity=False)
    digest.update(data)
    if digest.hexdigest() != BLOB:
        raise ValueError("unexpected SynTagRus revision")
    print("UD SHA256",sha256(data).hexdigest(),flush=True)
    return data


def sentences(data):
    import io
    sentence = []
    for line in io.BytesIO(data):
        if line.startswith(b"#"):
            continue
        if not line.strip():
            if sentence:
                yield sentence
            sentence = []
            continue
        row = line.decode("utf-8").split("\t")
        if row[0].isdecimal():
            sentence.append((row[1],normalize(row[2]),row[3]))
    if sentence:
        yield sentence


def pairs(catalog):
    targets = defaultdict(set)
    for r in catalog:
        for c in r["choices"]:
            x, y = r["lemma"],c["lemma"]
            if y:
                targets[x,r["pos"]].add(y)
                targets[y,r["pos"]].add(x)
    return targets


def match(source, lemma, pos, wanted):
    for p in parses(normalize(source)):
        if p.tag.POS != _POS[pos] or normalize(p.normal_form) != lemma:
            continue
        if any(f in p.tag for f in ("Name","Patr","Surn","Geox","Orgn","Abbr")):
            continue
        forms = sorted(s for s in _forms(p,wanted,pos) if normalize(s) != normalize(source))
        if forms:
            return forms[0].capitalize() if source.istitle() else forms[0]
    return None


def collect(catalog,data):
    targets = pairs(catalog)
    contexts = defaultdict(list)
    for j,line in enumerate(sentences(data)):
        used = set()
        for i,(surface,lemma,pos) in enumerate(line):
            if (lemma,pos) not in targets or (i>0 and surface[:1].isupper()):
                continue
            for other in sorted(targets[lemma,pos]):
                key = (lemma,other,pos)
                if key in used or len(contexts[key]) >= 3:
                    continue
                replacement = match(surface,lemma,pos,other)
                if not replacement:
                    continue
                left = max(0,i-8)
                tokens = tuple(tok for tok,_,_ in line[left:i+9])
                contexts[key].append((j,i,tokens,i-left,replacement))
                used.add(key)
    return contexts
