"""Optional S30-R consistency checks. Apply only after a normal detection."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
import re

from wassermark import grammar_verb as gv

from .role_pairs import words

MODELS={
    "en":("english-ewt","784bd0fa85e3d831fd02a55290d0acfd05c953159dc38cc33d52e1b28add9957"),
    "ru":("russian-syntagrus","16894d425ee328ace668a9d2f7ea5ff945468247d146333e8688f9200fa114e2"),
}
# E event, A actor description, P person, F object feature, O object, L place, V verb
TERM="EAPFOLV"
NEG=set("not no never neither nothing nobody cannot never before prior ни не никто никогда неверно неправда до перед".split())
LINK=set("after following после".split())
EN_PLACE=r"(?:near|to|past|by|beside|next to|close to|in front of) L"
RU_PLACE=r"(?:возле|у|около|рядом с|мимо|к|ко|недалеко от|неподалеку от) L"


@lru_cache(maxsize=16384)
def category(w):
    if w in gv._lookup() or w in ("hidden","seen"):
        return "V"
    event=gv.ge._load()[1].get(w)
    return TERM[event[0]] if event is not None else w


def order(text):
    tags=[category(w) for w in words(text)]
    reduced=[k for k in tags if len(k)==1 and k in TERM]
    return [k for k in reduced if k not in ("E","L")]==list("APVFO")


def controlled(text,lang):
    """Treat lexical classes as terminal symbols. One time and place phrase."""
    tokens=words(text)
    if set(tokens)&NEG:
        return False
    tags=[category(w) for w in tokens if lang=="ru" or w not in {"a","an","the"}]
    clauses=(r"(?:after|following) E",EN_PLACE,r"in one hand") if lang=="en" else (
        r"после E",RU_PLACE,r"в руке")
    line=" ".join(tags)
    for i,clause in enumerate(clauses):
        line,n=re.subn(r"(?<!\S)"+clause+r"(?!\S)","",line)
        line=" ".join(line.split())
        if i<2 and n!=1:
            return False
    if line=="A P V F O":
        return True
    if lang=="en":
        return bool(re.fullmatch(
            r"(?:F O was V by A P|A P who was with [a-z]+ V F O|A P V F O while [a-z]+ watched)",
            line))
    return bool(re.fullmatch(
        r"(?:F O V A P|A P котор(?:ый|ая) был[а]? с [а-я]+ V F O|A P V F O пока [а-я]+ наблюдал[а]?)",
        line))


@dataclass(frozen=True)
class Node:
    index: int
    word: str
    role: str
    pos: str
    head: int
    rel: str


class Parser:
    def __init__(self,path:Path,lang):
        from ufal.udpipe import Pipeline,Model
        model,digest=MODELS[lang]
        file=path/(model+".udpipe")
        with file.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=digest:
                raise ValueError(f"Different weights for {lang}")
        self.model=Model.load(str(file))
        if self.model is None:
            raise OSError("Unable to load parser")
        # Pipeline stores a non-owning pointer. Retain the Python model object.
        self.pipeline=Pipeline(self.model,"tokenize",Pipeline.DEFAULT,Pipeline.DEFAULT,"conllu")

    def parse(self,text):
        from ufal.udpipe import ProcessingError
        err=ProcessingError()
        result=self.pipeline.process(text,err)
        if err.occurred():
            raise ValueError(err.message)
        parsed=[]
        for line in result.splitlines():
            if not line or line.startswith("#"):
                continue
            fields=line.split("\t")
            if not fields[0].isdigit():
                continue
            word=gv.normalized(fields[1])
            parsed.append(Node(int(fields[0]),word,category(word),fields[3],int(fields[6]),fields[7]))
        return parsed

    def accepts(self,text):
        tokens=set(words(text))
        if tokens&NEG or not tokens&LINK:
            return False
        nodes=self.parse(text)
        roots=[n for n in nodes if n.head==0]
        if len(roots)!=1 or roots[0].role!="V":
            return False
        root=roots[0]
        subjects=[n for n in nodes if n.head==root.index and n.rel.startswith("nsubj")]
        if len(subjects)!=1:
            return False
        subject=subjects[0]
        if subject.role=="P" and subject.rel=="nsubj":
            return any(n.head==root.index and n.rel=="obj" and n.role=="O" for n in nodes)
        if subject.role=="O" and subject.rel.startswith("nsubj:pass"):
            return any(n.head==root.index and n.rel.startswith("obl") and n.role=="P"
                       and (n.rel=="obl:agent" or any(c.head==n.index and c.word=="by" for c in nodes))
                       for n in nodes)
        return False
