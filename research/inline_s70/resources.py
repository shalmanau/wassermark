"""Private, read-only experimental resources. The text never leaves this process."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
from pathlib import Path
import re
import sqlite3

import msgpack

from research.prose_model.order import Law
from research.prose_model.trees import Node, TreeEditor
from research.prose_model.syntax import _morph
from research.prose_variants.syntax import Syntax


DIGEST = {
    "ruwordnet.db":"584892becc590ab287aa5eb407204962f8ccb58283482fbbbe9e1a75b6d1bd53",
    "wikiwordnet.db":"f4a23e66ddca2c458e834b4fe94a58df5e25bde33f0c2c5d6e008b85c242326d",
    "large_ru.msgpack.gz":"0440613cc765c14a20fb9483225f2fec4d85e66672809076bcec9b29119f9b43",
    "lib/natasha/data/model/slovnet_morph_news_v1.tar":"54812762a641c742dbfa9c950c4b53bbb469301983077ed01b9f074643d540d3",
    "lib/natasha/data/model/slovnet_syntax_news_v1.tar":"0759ce82eaac4430f5b4ac27b2444aa6e4b6501ca38c2f45d62467265383d85e",
    "lib/natasha/data/emb/navec_news_v1_1B_250K_300d_100q.tar":"f07270833d78523edc5781538d67038e95b43975e4a7ae757c693b687f9cbfca",
}
_RUS = re.compile(r"[а-яё]{3,}")
_POS = {"ADJ":"ADJF","ADV":"ADVB","VERB":"VERB","NOUN":"NOUN"}


def normalize(s):
    return s.casefold().replace("ё","е")


def checked(home, name):
    f = home/name
    h = sha256()
    with f.open("rb") as stream:
        while b := stream.read(1024*1024):
            h.update(b)
    if h.hexdigest() != DIGEST[name]:
        raise ValueError(f"unverified resource {name}")
    return f


def index(home):
    sense = defaultdict(set)
    synsets = defaultdict(set)
    for n,(name,table) in enumerate((("ruwordnet.db","sense"),("wikiwordnet.db","synsets"))):
        path = checked(home,name)
        db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)
        try:
            db.execute("PRAGMA trusted_schema = OFF")
            for idx,lemma in db.execute(f"SELECT synset_id,lemma FROM {table}"):
                if not lemma or not _RUS.fullmatch(lemma.lower()):
                    continue
                x = normalize(lemma)
                sid = (n,idx)
                sense[x].add(sid)
                synsets[sid].add(x)
        finally:
            db.close()
    with gzip.open(checked(home,"large_ru.msgpack.gz"),"rb") as f:
        freq = msgpack.load(f,raw=False)
    if freq[0]!={"format":"cB","version":1}:
        raise ValueError("unexpected wordfreq format")
    known = {}
    for i,ls in enumerate(freq[1:]):
        if i>690:
            break
        for word in ls:
            known.setdefault(normalize(word),900-i)
    return dict(sense),dict(synsets),known


@lru_cache(maxsize=16384)
def parses(word):
    return tuple(p for p in _morph().parse(word) if p.is_known)


def _forms(source,candidate,pos):
    """Match the inflected surface, including case, mood, verbal aspect and voice."""
    a = source.tag
    slots = {
        "NOUN":("case","number","gender","animacy"),
        "ADJ":("case","number","gender","animacy"),
        "VERB":("aspect","tense","mood","number","person","gender","transitivity"),
        "ADV":(),
    }[pos]
    request = {getattr(a,k) for k in slots if getattr(a,k) and k not in ("aspect","transitivity")}
    for p in parses(candidate):
        if normalize(p.normal_form)!=candidate:
            continue
        if pos=="VERB":
            if p.tag.POS!="INFN" or p.tag.aspect!=a.aspect or p.tag.transitivity!=a.transitivity:
                continue
            if p.normal_form.endswith(("ся","сь"))!=source.normal_form.endswith(("ся","сь")):
                continue
        elif p.tag.POS!=_POS[pos]:
            continue
        if pos=="NOUN" and (a.animacy!=p.tag.animacy or a.gender!=p.tag.gender):
            continue
        if any(f in p.tag for f in ("Name","Patr","Surn","Geox","Slng","Arch","Erro","Abbr","Infr","Trad","Orgn")):
            continue
        q = p.inflect(request) if request else p
        if q and all(getattr(a,k)==getattr(q.tag,k) for k in slots):
            yield q.word


class Lexicon:
    def __init__(self,home):
        self.by_word,self.by_set,self.freq = index(home)

    @lru_cache(maxsize=16384)
    def proposals(self,surface,lemma,pos):
        token = normalize(surface)
        lemma = normalize(lemma)
        if pos not in _POS or not _RUS.fullmatch(token):
            return ()
        if not (src := self.by_word.get(lemma)):
            return ()
        matches = [p for p in parses(token) if p.tag.POS==_POS[pos] and normalize(p.normal_form)==lemma]
        if not matches:
            return ()
        p = matches[0]
        if any(f in p.tag for f in ("Geox","Surn","Name","Patr","Orgn","Abbr")):
            return ()
        source_frequency = self.freq.get(token,0)
        out = {}
        for candidate in sorted(set.union(*(self.by_set[k] for k in src))-{lemma}):
            other = self.by_word[candidate]
            shared = src&other
            same_resources = {key[0] for key in shared}
            # Resources can differ in coverage. Use only a resource in which
            # this relation occurs for the ambiguity calculation.
            ambiguity = min(sum(k[0]==i for k in src^other) for i in same_resources)
            for form in _forms(p,candidate,pos):
                if normalize(form)==token or not _RUS.fullmatch(form):
                    continue
                freq = self.freq.get(normalize(form),0)
                risk = 3*min(5,ambiguity) + max(0,source_frequency-freq)//35 + max(0,400-freq)//35
                flags = (risk,ambiguity,len(same_resources),source_frequency,freq)
                if form not in out or flags < out[form]:
                    out[form] = flags
        return tuple(sorted(out.items(),key=lambda x:(x[1][0],-x[1][4],x[0])))


class Resources:
    def __init__(self,home,udpipe,order):
        from slovnet import Syntax as SlovSyntax, Morph
        from navec import Navec

        self.ud = Syntax(Path(udpipe))
        self.law,self.doc = Law.load(Path(order))
        home = Path(home)
        self.navec = Navec.load(checked(home,"lib/natasha/data/emb/navec_news_v1_1B_250K_300d_100q.tar"))
        self.sl = SlovSyntax.load(checked(home,"lib/natasha/data/model/slovnet_syntax_news_v1.tar"))
        self.pos = Morph.load(checked(home,"lib/natasha/data/model/slovnet_morph_news_v1.tar"))
        self.sl.navec(self.navec)
        self.pos.navec(self.navec)
        self.lexicon = Lexicon(home)
        self.editor = TreeEditor(self.ud)

    @lru_cache(maxsize=8192)
    def second(self,words):
        a,b = self.sl(list(words)),self.pos(list(words))
        return tuple(Node(w.text,"",m.pos,"|".join(f"{k}={v}" for k,v in sorted(m.feats.items())),
                          int(w.head_id)-1,w.rel) for w,m in zip(a.tokens,b.tokens,strict=True))

    def clear(self):
        self.editor.cache.clear()
        self.second.cache_clear()
