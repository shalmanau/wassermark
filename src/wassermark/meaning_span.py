"""S98. Locally trained open-vocabulary Russian substitutions.

This component has no access to the payload, the original at read time or
any test sentences. Its scores are predictions of a possible paraphrase,
not truth probabilities. See research/meaning_infilling for the training
distribution and protocol.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import time

from .meaning_text import Edit, words


_TOKEN = re.compile(r"\w+(?:-\w+)*|[^\s]")
_WORD = re.compile(r"[а-яё]+(?:-[а-яё]+)*")
_SPAN = re.compile(r"[а-яё]+(?:-[а-яё]+)*(?: [а-яё]+(?:-[а-яё]+)*){0,2}")
# Do not train or apply substitutions to the scope of polarity, quantity,
# degree, epistemic status and time. No pairs of synonyms are hand specified.
_BLOCKED = frozenset(("не ни нет без или но никогда всегда только уже почти менее более раньше позже "
                      "все никто все-то ли якобы будто чтобы нельзя возможно никогда все-таки даже "
                      "должен должна должно должны сейчас очень может могли может быть если около").split())
_BARRIER = re.compile(r'''«[^»]*»|“[^”]*”|"[^"]*"|\[[^\]]*\]|\([^)]*\)''')
_PROTECTED = frozenset(("Name Surn Patr Geox Orgn UNKN Erro Abbr Init Slng Infr Arch Trad Prdx Apro Anum Poss Ques "
                        "Dmns Prnt Coll V-be Af-p").split())
_MAIN = frozenset("NOUN VERB ADJF ADVB INFN ADJS GRND PRTF PRTS".split())
_FUNCTION = frozenset("PREP CONJ PRCL ADVB".split())
_MATCH = ('case','number','gender','tense','person','mood','aspect','animacy','transitivity')


def norm(s):
    return s.casefold().replace('ё','е')


@dataclass(frozen=True)
class Focus:
    start: int
    end: int
    original: str
    left: str
    right: str
    title: bool

    def choose(self, alternative, cost=1.):
        return Edit(self.start,self.end,alternative.capitalize() if self.title else alternative,
                    cost,"infilling")


@dataclass(frozen=True)
class Suggestion:
    focus: Focus
    alt: str
    rank: int
    score: float
    forward: float
    backward: float
    self_a: float
    self_b: float
    agree: bool

    @property
    def support(self):
        return min(self.forward,self.backward)

    @property
    def odds(self):
        return (self.forward+self.backward-self.self_a-self.self_b)/2


def _safe(p):
    return not (p.tag.grammemes & _PROTECTED or p.tag.animacy=='anim' or p.tag.POS in ('NUMR','NPRO','COMP'))


def _analyses(term,graph):
    if (term in _BLOCKED or not _WORD.fullmatch(term) or '-' in term
            or not graph.m.word_is_known(term)):
        return ()
    parses=graph.parse(term)
    if not _safe(parses[0]):
        return ()
    return tuple(p for p in parses if p.score>.04 and _safe(p) and p.tag.POS in _MAIN|_FUNCTION)


def _compatible(a,b):
    if a.tag.POS!=b.tag.POS or a.normal_form==b.normal_form:
        return False
    if not all(getattr(a.tag,k)==getattr(b.tag,k) for k in _MATCH):
        return False
    return (a.normal_form.startswith('не')==b.normal_form.startswith('не')
            and a.normal_form.endswith(('ся','сь'))==b.normal_form.endswith(('ся','сь')))


def agree(source,dest,graph):
    """Match morphology, or the grammatical role of a connective phrase."""
    x,y=source.split(),dest.split()
    if any(w in _BLOCKED for w in y):
        return False
    if len(x)==len(y)==1:
        return any(_compatible(a,b) for a in _analyses(x[0],graph) for b in _analyses(y[0],graph))
    xp,yp=([_analyses(w,graph) for w in group] for group in (x,y))
    if not all(xp+yp):
        return False
    if all(any(p.tag.POS in _FUNCTION for p in ps) for ps in xp+yp):
        return True
    # Matched frames with the same argument structure. Other multiword cases
    # remain research samples until their effect can be measured separately.
    if len(x)!=len(y):
        return False
    return all(u==v or any(_compatible(a,b) for a in pp for b in qq)
               for u,v,pp,qq in zip(x,y,xp,yp))


def focuses(s,offset,graph,maximum=1):
    tokens=list(_TOKEN.finditer(s))
    spans=[m.span() for m in _BARRIER.finditer(s)]
    plain=[norm(m.group()) for m in tokens]
    options=[]
    for i,token in enumerate(tokens):
        word=token.group()
        known=_analyses(plain[i],graph)
        if ((i and word[0].isupper()) or word.isupper() or not known
                or any(a<token.end() and token.start()<b for a,b in spans)
                or i and plain[i-1] in ('не','ни')
                or i+1<len(plain) and plain[i+1].isdigit()):
            known=()
        options.append(known)
    for k in range(1,maximum+1):
        for i in range(len(tokens)-k+1):
            j=i+k
            if (not all(options[i:j]) or len(''.join(plain[i:j]))<3
                    or k==1 and not any(p.tag.POS in _MAIN for p in options[i])
                    or k>1 and not any(group[0].tag.POS in _FUNCTION for group in options[i:j])):
                continue
            start,end=tokens[i].start(),tokens[j-1].end()
            word=' '.join(plain[i:j])
            if norm(s[start:end])!=word:
                continue
            yield Focus(offset+start,offset+end,word,' '.join(plain[max(0,i-12):i]),
                        ' '.join(plain[j:j+12]),s[start].isupper())


class SpanModel:
    """CTranslate2 inference with the same token IDs used in training."""
    def __init__(self,path,threads=1):
        import ctranslate2
        from sentencepiece import SentencePieceProcessor
        path=Path(path)
        self.sp=SentencePieceProcessor(model_file=str(path/'spiece.model'))
        vocab=json.loads((path/'shared_vocabulary.json').read_bytes())
        self.vocab=vocab
        self.index={word:i for i,word in enumerate(vocab)}
        if len(vocab)!=len(self.sp) or len(self.index)!=len(vocab):
            raise ValueError('incompatible infilling vocabulary')
        self.eos=self.sp.eos_id()
        self.start,self.stop=(self.sp.piece_to_id('▁<extra_id_'+str(i)+'>') for i in range(2))
        if min(self.start,self.stop)<=2 or self.start==self.stop:
            raise ValueError('missing infilling markers')
        self.net=ctranslate2.Translator(str(path),compute_type='int8',device='cpu',intra_threads=threads)

    def inputs(self,r,v):
        parts=(self.sp.encode(r.left)[-20:]+[self.start]+self.sp.encode(v)+
               [self.stop]+self.sp.encode(r.right)[:20]+[self.eos])
        return [self.vocab[t] for t in parts]

    def _outputs(self,s):
        return [self.vocab[t] for t in self.sp.encode(s)]

    def _decode(self,ids):
        return self.sp.decode([self.index[t] for t in ids])

    def _scores(self,pairs):
        keys=list(pairs)
        outputs=self.net.score_batch([self.inputs(f,s) for f,s,t in keys],
                                     [self._outputs(t) for f,s,t in keys],
                                     max_batch_size=40,max_input_length=0)
        return {k:sum(r.log_probs) for k,r in zip(keys,outputs,strict=True)}

    def suggest(self,positions,graph,beams=4,deadline=float('inf'),matched_only=True):
        """Generate and re-score both directions. No caching across documents."""
        for begin in range(0,len(positions),24):
            if time.monotonic()>deadline:
                break
            block=positions[begin:begin+24]
            outputs=self.net.translate_batch([self.inputs(f,f.original) for f in block],
                        beam_size=beams,num_hypotheses=beams,max_input_length=0,
                        max_decoding_length=12,return_scores=True,length_penalty=.75,
                        disable_unk=True,min_decoding_length=1)
            need={}
            candidates=[]
            for f,group in zip(block,outputs,strict=True):
                x=f.original
                seen={x}
                for rank,(seq,score) in enumerate(zip(group.hypotheses,group.scores,strict=True)):
                    y=self._decode(seq)
                    if y in seen or not _SPAN.fullmatch(y) or words(x)==words(y):
                        continue
                    seen.add(y)
                    ok=agree(x,y,graph)
                    if not ok and matched_only:
                        continue
                    candidates.append((f,y,rank,score,ok))
                    for a,b in ((x,x),(x,y),(y,x),(y,y)):
                        need[f,a,b]=None
            if not candidates or time.monotonic()>deadline:
                continue
            scores=self._scores(need)
            for f,y,rank,score,ok in candidates:
                x=f.original
                yield Suggestion(f,y,rank,score,scores[f,x,y],scores[f,y,x],
                                 scores[f,x,x],scores[f,y,y],ok)
