"""Blind mixed-radix coding of stable editorial alternatives in ordinary prose.

The detector sees only prose. A public layout reserves a protected code and a
disjoint exact-reading code. The marker, byte widths and alphabets share one
null budget. See research/prose_codec/ for the observation model and limits.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import hashlib
import math
import string

from . import prose_variants as variants
from .live_events import payload_fields
from .live_mark import MarkError

_GRID = 1 << 256
_LIMIT = 24_000
_ACTIVE_BITS = 104
_ALPHABETS = {
    "latin": tuple(c.encode() for c in string.ascii_lowercase),
    "russian": tuple(sorted(c.encode() for c in "абвгдеёжзийклмнопрстуфхцчшщъыьэюя")),
}


def _digits(rank, bases):
    result = []
    for r in reversed(bases):
        rank,d = divmod(rank,r)
        result.append(d)
    if rank:
        raise ValueError("rank outside the product")
    return tuple(reversed(result))


def _number(digits,bases):
    k = 0
    for v,r in zip(digits,bases,strict=True):
        if not 0<=v<r:
            raise ValueError("invalid digit")
        k = k*r+v
    return k


@dataclass(frozen=True)
class _Alphabet:
    name: str
    length: int

    @property
    def size(self):
        return len(_ALPHABETS[self.name])**self.length

    @property
    def width(self):
        return self.length*len(_ALPHABETS[self.name][0])

    def less(self,data):
        """Number of alphabet words lexically before data, and membership."""
        letters = _ALPHABETS[self.name]
        n,step = len(letters),len(letters[0])
        total = 0
        for i in range(self.length):
            c = data[i*step:(i+1)*step]
            p = bisect_left(letters,c)
            total += p*n**(self.length-i-1)
            if p==n or letters[p]!=c:
                return total,False
        return total,True

    def unrank(self,index):
        alphabet = _ALPHABETS[self.name]
        return b"".join(alphabet[i] for i in _digits(index,[len(alphabet)]*self.length))


@dataclass(frozen=True)
class _Block:
    start: int
    end: int
    width: int
    alphabet: _Alphabet | None
    earlier: tuple[_Alphabet,...]

    def decode(self,index):
        offset = index-self.start
        if not self.width:
            return None
        if self.alphabet:
            return self.alphabet.unrank(offset)
        # Complement of previously promoted alphabets at this exact byte width.
        lo,hi = offset,self.end-self.start+sum(a.size for a in self.earlier)-1
        if self.earlier:
            while lo<hi:
                m = (lo+hi)//2
                data = m.to_bytes(self.width,"big")
                through = m+1-sum(k+int(hit) for k,hit in (a.less(data) for a in self.earlier))
                if through<=offset:
                    lo = m+1
                else:
                    hi = m
        return lo.to_bytes(self.width,"big")


def _catalogue():
    # Promoting a class never makes two different indices mean the same bytes.
    order = ("m0","l1","b1","r1","l2","b2","r2","l3","r3","l4","r4",
             "l5","b3","l6","b4","l7","l8","b5","b6","b7","b8")
    blocks,seen = [],[]
    first = 0
    for tag in order:
        length = int(tag[1])
        family = {"l":"latin","r":"russian"}.get(tag[0])
        a = _Alphabet(family,length) if family else None
        width = a.width if a else length
        earlier = tuple(g for g in seen if g.width==width)
        count = a.size if a else (1<<(width*8))-sum(g.size for g in earlier)
        blocks.append(_Block(first,first+count,width,a,earlier))
        first += count
        if a:
            seen.append(a)
    return tuple(blocks)


_BOOK = _catalogue()
_CORE = next(b.end for b in _BOOK if b.alphabet==_Alphabet("latin",2))


def _index(raw):
    if raw is None:
        return 0
    if not isinstance(raw,bytes) or not 1<=len(raw)<=8:
        raise MarkError("Ожидается метка без данных или от 1 до 8 байтов.")
    for b in _BOOK:
        if b.width!=len(raw):
            continue
        if b.alphabet:
            rank,present = b.alphabet.less(raw)
            if present:
                return b.start+rank
        else:
            return b.start+int.from_bytes(raw,"big")-sum(a.less(raw)[0] for a in b.earlier)
    raise AssertionError("incomplete byte catalogue")


def _payload(index):
    for b in _BOOK:
        if b.start<=index<b.end:
            return b.decode(index)
    raise ValueError("unknown payload")


def _whole(limit):
    return max((b.end for b in _BOOK if b.end<=limit),default=0)


def _capacity(count):
    sizes = dict(max_bytes=0,latin=0,russian=0,marker=bool(count))
    for b in _BOOK:
        if b.end>count:
            break
        if b.alphabet:
            sizes[b.alphabet.name] = b.alphabet.length
        else:
            sizes["max_bytes"] = b.width
    return sizes


def _columns(bases):
    """Pack disjoint nonzero binary subspaces. Failure disables correction only."""
    dims = [(r-1).bit_length() for r in bases]
    order = sorted(range(len(bases)),key=lambda i:-dims[i])
    lower = max(sum(dims[i] for i in order[:2]),
                sum((1<<d)-1 for d in dims).bit_length())
    for h in range(lower,11):
        used,columns = {0},[None]*len(bases)
        for i in order:
            span = [0]
            for _ in range(dims[i]):
                v = next((v for v in range(1,1<<h)
                          if v not in span and all((v^x) not in used for x in span)),None)
                if v is None:
                    break
                span += [v^x for x in span]
            if len(span)<bases[i]:
                break
            used.update(span)
            columns[i] = tuple(span[:bases[i]])
        else:
            return tuple(columns),1<<h
    return None


class _Layer:
    """One XOR coset with rank and nearest word in a rank interval."""
    def __init__(self,bases,packed=None):
        self.bases = tuple(bases)
        self.cols,size = packed or (tuple((0,)*r for r in self.bases),1)
        self.which = {}
        if packed:
            for i,column in enumerate(self.cols):
                for a in column:
                    for b in column:
                        if a!=b and self.which.setdefault(a^b,i)!=i:
                            raise ArithmeticError("overlapping error syndromes")
        rows = [(1,)+(0,)*(size-1)]
        for col in reversed(self.cols):
            tail = rows[-1]
            rows.append(tuple(sum(tail[s^w] for w in col) for s in range(size)))
        self.rows = tuple(reversed(rows))
        self.target = max(range(size),key=self.rows[0].__getitem__)
        self.count = self.rows[0][self.target]
        self.size = size

    def recover(self,digits):
        """Return the rank and number corrected, or None outside the one-error ball."""
        values = list(digits)
        delta = self.target
        for col,d in zip(self.cols,values,strict=True):
            delta ^= col[d]
        if delta:
            i = self.which.get(delta)
            if i is None:
                return None
            col = self.cols[i]
            value = col[values[i]]^delta
            if value not in col:
                return None
            values[i] = col.index(value)
        rank,s = 0,self.target
        for i,(col,d) in enumerate(zip(self.cols,values,strict=True)):
            rank += sum(self.rows[i+1][s^w] for w in col[:d])
            s ^= col[d]
        return rank,int(bool(delta))

    def nearest(self,source,lo,hi):
        """Minimize the number of substituted slots jointly, with stable ties."""
        if not 0<=lo<hi<=self.count:
            raise ValueError("invalid rank interval")
        infinity = len(source)+1
        best = [(0,)+(infinity,)*(self.size-1)]
        for col,old in reversed(tuple(zip(self.cols,source,strict=True))):
            later = best[-1]
            best.append(tuple(min(later[s^v]+(j!=old) for j,v in enumerate(col))
                              for s in range(self.size)))
        best.reverse()

        def nearest_suffix(i,s):
            out = []
            for j in range(i,len(source)):
                for d,v in enumerate(self.cols[j]):
                    if best[j][s]==best[j+1][s^v]+(d!=source[j]):
                        out.append(d)
                        s ^= v
                        break
            return tuple(out)

        def search(i,s,left,right):
            if left==0 and right==self.rows[i][s]:
                return best[i][s],nearest_suffix(i,s)
            pos,result = 0,None
            for j,v in enumerate(self.cols[i]):
                size = self.rows[i+1][s^v]
                a,b = max(0,left-pos),min(size,right-pos)
                if a<b:
                    cost,rest = search(i+1,s^v,a,b)
                    candidate = (cost+(j!=source[i]),(j,)+rest)
                    if result is None or candidate<result:
                        result = candidate
                pos += size
                if pos>=right:
                    break
            if result is None:
                raise ArithmeticError("empty subinterval")
            return result
        return search(0,self.target,lo,hi)[1]


@dataclass(frozen=True)
class _Range:
    start: int
    messages: int
    volume: int

    def interval(self,index):
        i = index-self.start
        if not 0<=i<self.messages:
            raise ValueError("rank outside catalogue")
        return (i*self.volume+self.messages-1)//self.messages,((i+1)*self.volume+self.messages-1)//self.messages

    def read(self,rank):
        if 0<=rank<self.volume:
            return self.start+rank*self.messages//self.volume
        return None


class _Plan:
    def __init__(self,bases,alpha):
        self.bases = bases
        product = math.prod(bases)
        self.bits = product.bit_length()-1
        self.ball = 1+sum(r-1 for r in bases)
        # At most ceil(grid/product) uniform integers yield any translation.
        self.mass = (_GRID+product-1)//product
        budget = int(min(Fraction(str(alpha)),Fraction(alpha))*_GRID/self.mass)
        self.ecc = None
        core = _whole(min(_CORE,budget))
        protected = 0
        if len(bases)>=3 and budget>=self.ball:
            packed = _columns(bases[2:])
            if packed:
                self.ecc = _Layer(bases[2:],packed)
                for b in _BOOK:
                    if b.end>self.ecc.count or b.end*self.ball+max(0,core-b.end)>budget:
                        break
                    protected = b.end
        self.guard = 2 if protected else 0
        suffix = bases[self.guard:]
        self.direct = _Layer(suffix)
        remaining = min(budget-protected*self.ball,self.direct.count)
        total = _whole(protected+remaining)
        direct = total-protected
        spare = budget-protected*self.ball-direct
        volume = min(self.ecc.count,protected+spare//self.ball) if protected else 0
        exact = min(self.direct.count,budget-volume*self.ball) if direct else 0
        self.a = _Range(0,protected,volume)
        self.b = _Range(protected,direct,exact)
        self.total = total
        self.used = volume*self.ball+exact
        self.price = _price(self.used,self.mass)
        if self.used>budget or self.price>alpha:
            raise ArithmeticError("public price exceeds allocation")

    def selection(self,source,index):
        if index>=self.total:
            return None
        flag = index<self.a.messages
        layer,region = (self.ecc,self.a) if flag else (self.direct,self.b)
        prefix = tuple(0 if flag else r-1 for r in self.bases[:self.guard])
        body = layer.nearest(source[self.guard:],*region.interval(index))
        return prefix+body

    def decode(self,word):
        body = word[self.guard:]
        if self.guard and (hit:=self.ecc.recover(body)) is not None:
            rank,changed = hit
            changed += sum(v!=0 for v in word[:self.guard])
            if changed<=1 and (index:=self.a.read(rank)) is not None:
                return index,True,bool(changed)
        if all(v==r-1 for v,r in zip(word[:self.guard],self.bases[:self.guard],strict=True)):
            rank = _number(body,self.direct.bases)
            index = self.b.read(rank)
            if index is not None:
                return index,False,False
        return None


def _price(used,mass):
    exact = Fraction(used*mass,_GRID)
    q = float(exact)
    return math.nextafter(q,math.inf) if q<exact else q


@lru_cache(maxsize=8)
def _plan(bases,alpha):
    return _Plan(bases,alpha)


def _slots(text):
    if not isinstance(text,str) or len(text)>_LIMIT:
        raise MarkError("Нужен абзац длиной до 24 000 символов.")
    return variants.collect(text)


def _layout(slots):
    # Limit work and never discard a selectable form within an active position.
    active,product = [],1
    for i,slot in enumerate(slots):
        radix = len(slot.variants)
        if not 2<=radix<=32:
            continue
        if (product*radix).bit_length()-1>_ACTIVE_BITS:
            break
        active.append(i)
        product *= radix
    order = tuple(sorted(active,key=lambda i:(len(slots[i].variants),i)))
    return order,tuple(len(slots[i].variants) for i in order)


def _verify(text,slots,choices):
    try:
        result = variants.apply(text,choices)
    except variants.VariantError as exc:
        raise MarkError("Редактура меняет разбор абзаца. Передача отменена.") from exc
    check = _slots(result)
    if len(check)!=len(slots) or any(
        before.family!=after.family or before.variants!=after.variants or after.current!=digit
        for before,after,digit in zip(slots,check,choices,strict=True)
    ):
        raise MarkError("После правки изменился набор формулировок. Передача отменена.")
    return result


class ProseCodec:
    """A fixed public profile, private random translation, no original on reading."""
    def __init__(self,key: bytes,*,alpha=.001):
        if not isinstance(key,bytes) or not 16<=len(key)<=64:
            raise MarkError("Для редакторского кода нужен ключ от 16 до 64 байтов.")
        if isinstance(alpha,bool) or not isinstance(alpha,(float,int)) or not 0<alpha<=1:
            raise MarkError("Уровень должен быть положительным и не больше единицы.")
        self._key = key
        self.alpha = float(alpha)

    def cost(self,text):
        _,bases = _layout(_slots(text))
        return _plan(bases,self.alpha).price

    def capacity(self,text):
        _,bases = _layout(_slots(text))
        plan = _plan(bases,self.alpha)
        full = _capacity(plan.total)
        protected = _capacity(plan.a.messages)
        return dict(slots=len(bases),radices=list(bases),bits=plan.bits,cost=plan.price,
                    **full,protected_bytes=protected["max_bytes"],
                    protected_latin=protected["latin"],protected_russian=protected["russian"],
                    protected_marker=protected["marker"])

    def can_embed(self,text,raw):
        """Public capacity only. The final round-trip check can still reject edits."""
        _,bases = _layout(_slots(text))
        return _index(raw)<_plan(bases,self.alpha).total

    def _shift(self,bases,kind=b"auto"):
        # Statistical model: the independent domain-separated draw is uniform.
        h = hashlib.blake2b(kind+b"\0"+bytes(bases),key=self._key,
                            person=b"wm.prose.shift1",digest_size=32)
        return _digits(int.from_bytes(h.digest(),"big")%math.prod(bases),bases)

    def _view(self,slots,kind=b"auto"):
        order,bases = _layout(slots)
        shift = self._shift(bases,kind)
        digits = tuple((slots[i].current+s)%r for i,s,r in zip(order,shift,bases,strict=True))
        return order,bases,shift,digits

    def _render(self,text,slots,order,shift,chosen):
        values = [s.current for s in slots]
        for i,s,d in zip(order,shift,chosen,strict=True):
            values[i] = (d-s)%len(slots[i].variants)
        changed = sum(s.current!=c for s,c in zip(slots,values,strict=True))
        return _verify(text,slots,values),changed

    def read(self,text):
        order,bases,_,digits = self._view(_slots(text))
        plan = _plan(bases,self.alpha)
        hit = plan.decode(digits)
        if hit is None:
            reason = "В абзаце мало обратимых формулировок." if not plan.total else "Метка не обнаружена."
            details = dict(detected=False,p=1.,reason=reason,protected=False,corrected=False,
                           **payload_fields(None))
        else:
            idx,protected,changed = hit
            reason = ("Исправлен один вариант." if changed else "Прочитано с защитой одной позиции.") if protected else "Прочитано без исправления правок."
            details = dict(detected=True,p=plan.price,reason=reason,protected=protected,
                           corrected=changed,**payload_fields(_payload(idx)))
        return dict(channel="prose",nominal=self.alpha,cost=plan.price,slots=len(order),**details)

    def write(self,text,raw):
        idx = _index(raw)
        slots = _slots(text)
        order,bases,shift,digits = self._view(slots)
        plan = _plan(bases,self.alpha)
        chosen = plan.selection(digits,idx)
        if chosen is None:
            raise MarkError(f"Недостаточно обратимых вариантов в абзаце. Доступно {plan.bits} бит до служебных проверок. Добавьте содержательные подробности или сократите сообщение.")
        result,changed = self._render(text,slots,order,shift,chosen)
        hit = self.read(result)
        if (not hit["detected"] or hit["corrected"] or hit["hex"]!=payload_fields(raw)["hex"]
                or hit["protected"]!=(idx<plan.a.messages)):
            raise MarkError("Контрольное чтение не восстановило все данные. Передача отменена.")
        return dict(text=result,changed=changed,**hit)

    def can_embed_known(self,text,raw,kind):
        spec = _format(kind)
        _,bases = _layout(_slots(text))
        return _format_index(raw,spec) is not None and math.prod(bases)>=spec[2]

    def read_known(self,text,kind):
        """Decode an agreed format. This is intentionally not an origin test."""
        spec = _format(kind)
        order,bases,_,digits = self._view(_slots(text),kind.encode("ascii"))
        layer,protected = _known_layer(bases,spec[2])
        result = dict(channel="prose_known",known=True,detected=False,p=None,
                      nominal=None,cost=None,slots=len(order),kind=kind)
        hit = layer.recover(digits) if layer.count>=spec[2] else None
        if hit is None:
            return dict(decoded=False,reason="Недостаточная ёмкость или несовместимая правка.",
                        corrected=False,protected=protected,**payload_fields(None),**result)
        rank,changes = hit
        index = rank*spec[2]//layer.count
        alphabet,width,_ = spec
        raw = alphabet.unrank(index) if alphabet else index.to_bytes(width,"big")
        return dict(decoded=True,reason="Чтение в согласованном формате. Наличие метки не проверяется.",
                    corrected=bool(changes),protected=protected,**payload_fields(raw),**result)

    def write_known(self,text,raw,kind):
        spec = _format(kind)
        index = _format_index(raw,spec)
        if index is None:
            raise MarkError("Сообщение не соответствует согласованным алфавиту и длине.")
        slots = _slots(text)
        order,bases,shift,digits = self._view(slots,kind.encode("ascii"))
        layer,protected = _known_layer(bases,spec[2])
        if layer.count<spec[2]:
            raise MarkError(f"В абзаце {math.prod(bases)} вариантов. Для этого формата нужно не менее {spec[2]}.")
        choices = layer.nearest(digits,*_Range(0,spec[2],layer.count).interval(index))
        result,changed = self._render(text,slots,order,shift,choices)
        hit = self.read_known(result,kind)
        if (not hit["decoded"] or hit["corrected"] or hit["hex"]!=raw.hex()
                or hit["protected"]!=protected):
            raise MarkError("Контрольное чтение не восстановило все данные. Передача отменена.")
        return dict(text=result,changed=changed,**hit)


def _format(kind):
    if (not isinstance(kind,str) or not kind or kind[:-1] not in ("latin","russian","bytes")
            or kind[-1] not in "12345678" or kind[:-1]=="russian" and int(kind[-1])>4):
        raise MarkError("Укажите согласованный алфавит и длину сообщения до 8 байтов.")
    n = int(kind[-1])
    if kind[:-1]=="bytes":
        return None,n,1<<(8*n)
    a = _Alphabet(kind[:-1],n)
    return a,a.width,a.size


def _format_index(raw,spec):
    a,width,_ = spec
    if not isinstance(raw,bytes) or len(raw)!=width:
        return None
    if not a:
        return int.from_bytes(raw,"big")
    rank,match = a.less(raw)
    return rank if match else None


@lru_cache(maxsize=4)
def _known_layer(bases,messages):
    if messages*(1+sum(r-1 for r in bases))<=math.prod(bases):
        packed = _columns(bases)
        if packed:
            layer = _Layer(bases,packed)
            if layer.count>=messages:
                return layer,True
    return _Layer(bases),False
