"""One-way morphological editor. Neither a message nor a key enters here."""
from __future__ import annotations

from collections import Counter
import hashlib
from itertools import combinations
from math import log
from pathlib import Path
import re

from research.prose_model.syntax import distance
from research.prose_model.trees import ATOM, TreeEditor, same_tree
from research.prose_variants.syntax import Syntax
from wassermark.wordcode import words
from .order import Prior, blocks
from .reader import Option

DIGEST = {
    "navec_news_v1_1B_250K_300d_100q.tar":"f07270833d78523edc5781538d67038e95b43975e4a7ae757c693b687f9cbfca",
    "slovnet_ner_news_v1.tar":"16c3343a6572ddf0e2b2fc1923113de15a7f5ca5bde90e780dd590418665603e",
    "slovnet_syntax_news_v1.tar":"0759ce82eaac4430f5b4ac27b2444aa6e4b6501ca38c2f45d62467265383d85e",
}
SAFE = re.compile(r"[а-яёА-ЯЁ0-9 ,.!?—:;–…()\-]+")
SPLIT = re.compile(r"(?<=[.!?…])(?=\s+\S)|(?<=\S)(?=[ \t]*\n[ \t]*\S)")
MODES = ("U","F","S")


def fragments(text):
    """Preserve all original separators. Unsupported spans are copied."""
    pieces = SPLIT.split(text)
    result = []
    carry = ""
    for line in pieces:
        if words(line):
            result.append(carry+line)
            carry = ""
        else:
            carry += line
    if carry and result:
        result[-1] += carry
    if not result:
        raise ValueError("no word-bearing units")
    assert "".join(result)==text
    return result


def frozen_intervals(text):
    """Never move words in direct quotations, including those spanning lines."""
    rx = re.compile(r'«[^»]*(?:»|\Z)|“[^”]*(?:”|\Z)|„[^“]*(?:“|\Z)|"[^"]*(?:"|\Z)')
    return [(m.start(),m.end()) for m in rx.finditer(text)]


def moves(tree,prior):
    """Each option moves one intact dependent block among siblings."""
    base = tuple(range(len(tree)))
    anchors = tuple(i for i,t in enumerate(tree)
                    if t.finite or t.pos in {"PROPN","NUM","AUX","VERB"} or t.text.isdecimal())
    keys = set(anchors)
    yielded = set()
    for seq in blocks(tree):
        for i,moved in enumerate(seq):
            if moved.role=="pred":
                continue
            for j in range(max(0,i-3),min(len(seq),i+4)):
                if i==j:
                    continue
                now = list(seq)
                now.insert(j,now.pop(i))
                order = (base[:seq[0].start]+tuple(x for b in now for x in range(b.start,b.stop))
                         +base[seq[-1].stop:])
                if order in yielded or tuple(x for x in order if x in keys)!=anchors:
                    continue
                yielded.add(order)
                strict = True
                penalty = 0.
                for a,b in combinations(now,2):
                    if a.start<b.start:
                        continue
                    roles = {a.role,b.role}
                    if len(roles)<2 or not roles.intersection({"advmod","obl"}):
                        strict = False
                    if any(z.pos=="PRON" and z.role!="nsubj" for z in (a,b)):
                        strict = False
                    if "advmod" in roles and "nsubj" in roles:
                        strict = False
                    if b.role=="advmod" and now[-1] is b and b.stop!=len(tree):
                        strict = False
                    p = prior.probability(a,b)
                    if p<.08:
                        strict = False
                    penalty += log((1-p)/p)
                yield order,round(penalty,7),strict and penalty<=2.4


def render(line,tokens,tree,order,protected):
    """Change no token except initial capital movement under a fixed map."""
    out = []
    end = 0
    for pos,i in enumerate(order):
        t = tokens[pos]
        word = tree[i].text
        if not i and pos and not protected and tree[i].pos!="PROPN" and (len(word)==1 or not word.isupper()):
            word = word[:1].lower()+word[1:]
        if not pos and i and (tree[0].text[:1].isupper() or tree[0].text.isdecimal()):
            word = word[:1].upper()+word[1:]
        out.extend((line[end:t.start()],word))
        end = t.end()
    out.append(line[end:])
    return "".join(out)


def verified(home,folder,name):
    f = home/folder/name
    with f.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=DIGEST[name]:
            raise ValueError("different model weights")
    return f


def second_equal(first,second,order):
    if len(first)!=len(second) or len(first)!=len(order):
        return False
    for pos,t in enumerate(second):
        old = first[order[pos]]
        parent = order[int(t.head_id)-1] if int(t.head_id) else -1
        if old.rel!=t.rel or (int(old.head_id)-1)!=parent:
            return False
    return True


class Editor:
    def __init__(self,natasha,udpipe,order):
        from navec import Navec
        from slovnet import NER, Syntax as Dependency
        self.editor = TreeEditor(Syntax(udpipe))
        self.prior = Prior.load(order)
        home = Path(natasha)
        vectors = Navec.load(verified(home,"emb","navec_news_v1_1B_250K_300d_100q.tar"))
        self.ner = NER.load(verified(home,"model","slovnet_ner_news_v1.tar")).navec(vectors)
        self.syntax = Dependency.load(verified(home,"model","slovnet_syntax_news_v1.tar")).navec(vectors)

    def spans(self,line):
        markup = self.ner(line)
        return tuple((s.type,line[s.start:s.stop]) for s in markup.spans)

    def row(self,line,stats,protected=False):
        seq = tuple(words(line))
        base = Option(seq,line,0)
        rows = {k:[base] for k in MODES}
        if protected or not SAFE.fullmatch(line.strip()):
            stats["frozen"] += 1
            return rows
        tokens = list(ATOM.finditer(line))
        tree = self.editor.parse(line.strip())
        if not tree or len(tokens)!=len(tree):
            stats["unsupported"] += 1
            return rows
        entities = self.spans(line.strip())
        stats["entities"] += len(entities)
        protect_initial = bool(entities and line.strip().startswith(entities[0][1]))
        proposals = {}
        for order,penalty,strict in moves(tree,self.prior):
            replacement = render(line,tokens,tree,order,protect_initial)
            dest = tuple(words(replacement))
            if dest==seq:
                continue
            d = distance(seq,dest)
            if d>6 or 2*d>len(seq):
                continue
            assert Counter(seq)==Counter(dest)
            record = (not strict,d,penalty,order,replacement)
            if dest not in proposals or record<proposals[dest]:
                proposals[dest] = record
        stats["proposed"] += len(proposals)
        aux = None
        for seq,record in sorted(proposals.items(),key=lambda z:z[1])[:24]:
            loose,d,_,order,txt = record
            after = self.editor.parse(txt.strip())
            if not same_tree(tree,after,order):
                stats["tree"] += 1
                continue
            if entities!=self.spans(txt.strip()):
                stats["ner"] += 1
                continue
            item = Option(seq,txt,d)
            rows["U"].append(item)
            if loose:
                continue
            rows["F"].append(item)
            if aux is None:
                aux = self.syntax([t.text for t in tree]).tokens
            other = self.syntax([t.text for t in after]).tokens
            if second_equal(aux,other,order):
                rows["S"].append(item)
        return rows

    def document(self,text):
        self.editor.cache.clear()
        out = {k:[] for k in MODES}
        stats = Counter()
        protected = frozen_intervals(text)
        start = 0
        for line in fragments(text):
            end = start+len(line)
            rows = self.row(line,stats,any(a<end and start<b for a,b in protected))
            for mode in MODES:
                out[mode].append(rows[mode])
            start = end
        self.editor.cache.clear()
        return out,dict(stats)
