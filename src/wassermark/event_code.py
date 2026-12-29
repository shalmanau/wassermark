"""S23: variable-length byte payload in partial, unordered rows of three roles.

The decoder sees no message length, order, original story or model identity.
It checks visible links, not the truth of the text. Reading is a single test.
"""
from dataclasses import dataclass,field
from fractions import Fraction
from functools import lru_cache
from itertools import product
import math
from operator import index
import secrets

import numpy as np

from . import event_polynomial as rs

Q=161
EXTENDED=187
INITIAL=((),(),("01","01"),("120","201"),("1032","1023"),("42310","12043"),
         ("041235","342510"),("1462053","0132645"),("72143506","12560437"))
ROBUST=((),(),("01","01"),("120","201"),("0123","0123"),("24013","13240"),
        ("031452","540132"),("4615320","6205314"),("64752103","34702156"))


def _fields(version):
    return rs.INSERT_PRIME if version=="insert" else rs.PRIME


def _alphabet(version):
    return EXTENDED if version in ("plus","insert") else Q


def _int(x):
    if isinstance(x,(bool,np.bool_)):
        raise ValueError("Booleans are not event indices")
    try:
        return index(x)
    except TypeError as e:
        raise ValueError("Expected integer event index") from e


@dataclass(frozen=True)
class EventKey:
    permutations:tuple=field(repr=False)

    def __post_init__(self):
        if len(self.permutations)!=3:
            raise ValueError("Expected three independent permutations")
        rows=tuple(tuple(map(_int,row)) for row in self.permutations)
        q=len(rows[0])
        if q not in (Q,EXTENDED) or any(sorted(row)!=list(range(q)) for row in rows):
            raise ValueError("Invalid event dictionary key")
        object.__setattr__(self,"permutations",rows)

    @property
    def q(self):
        return len(self.permutations[0])

    @classmethod
    def demo(cls,seed,*,q=Q):
        if q not in (Q,EXTENDED):
            raise ValueError("Invalid vocabulary size")
        gen=np.random.default_rng(seed)
        return cls(tuple(gen.permutation(q) for _ in range(3)))

    @classmethod
    def fresh(cls,*,q=Q):
        if q not in (Q,EXTENDED):
            raise ValueError("Invalid vocabulary size")
        gen=secrets.SystemRandom()
        return cls(tuple(gen.sample(range(q),q) for _ in range(3)))


def number(data):
    if data is None:
        return 0
    if type(data) is not bytes or not 1<=len(data)<=8:
        raise ValueError("Provide 1 to 8 bytes, or None for a watermark alone")
    return rs.SIZES[len(data)-1]+int.from_bytes(data,"big")


def extract_bytes(slot):
    if slot==0:
        return None
    n=next(n for n in range(1,9) if slot<rs.SIZES[n])
    return (slot-rs.SIZES[n-1]).to_bytes(n,"big")


@lru_cache(maxsize=32)
def intervals(n,version):
    """First and last (exclusive) hidden indices in each evaluation position."""
    p=_fields(version)[n]
    if version in ("plus","insert") and n==2:
        return ((0,p),)*3+((EXTENDED-p,EXTENDED),)*3
    scheme=INITIAL if version=="b" else ROBUST
    ranks=scheme[n]
    offset=0
    if version=="insert" and n==4:
        ranks=("2103","3012")
        offset=26
    block=[None]*(3*n)
    for a,order in enumerate((range(n),*ranks)):
        rank=list(map(int,order))
        pos=offset
        for j in sorted(range(n),key=rank.__getitem__):
            t=3*j+a
            width=18 if n==8 and t<16 else p
            block[t]=(pos,pos+width)
            pos+=width
        if pos>_alphabet(version):
            raise ArithmeticError("Dictionary too short for code")
    return tuple(block)


def radius(n,s,version):
    if not max(4,rs.DIM[n])<=s<=3*n:
        return -1
    if version=="b" or (n==2 and s==5 and version=="c"):
        return 0
    return (s-rs.DIM[n])//2


def _price(n,r,s,e,version):
    t=s-e
    q=_alphabet(version)
    bound=r if q==EXTENDED else n
    u,v=divmod(t,bound)
    denominator=math.perm(q,bound)**u*math.perm(q,v)
    return Fraction(rs.SIZES[n]*math.perm(n,r)*math.comb(s,e),denominator)


@lru_cache(maxsize=1024)
def _ordinary(r,s,version="c",fixed=None):
    """Only public shape parameters. There is no key-dependent model selection."""
    if version not in ("a","b","c","plus","insert"):
        raise ValueError("Unknown event version")
    if version=="a":
        if fixed not in (2,None):
            raise ValueError("The fixed two-event profile requires two events")
        fixed=2
    if fixed is not None and fixed not in range(2,9):
        raise ValueError("Choose 2 to 8 events")
    if not 1<=r<=8 or not r<=s<=3*r:
        return (),Fraction()
    options=[]
    fee=Fraction(0)
    for n in (range(2,9) if fixed is None else (fixed,)):
        if r>n:
            continue
        e=radius(n,s,version)
        if e>=0:
            fee+=_price(n,r,s,e,version)
            options.append((n,e))
    return tuple(options),fee


def _up(fee):
    return math.nextafter(float(fee),math.inf) if fee else 0.


def plan(r,s,version="c",fixed=None):
    """Ordinary observations only. For S26b also charge for subset tests via full_plan."""
    options,fee=_ordinary(r,s,version,fixed)
    return options,_up(fee)


@lru_cache(maxsize=1024)
def full_plan(r,s,f,version="insert",fixed=None):
    """Charge before looking at values for all ordinary and all complete-row tests."""
    if not 0<=f<=r or not r+2*f<=s<=2*r+f:
        raise ValueError("Invalid event shape")
    options,fee=_ordinary(r,s,version,fixed)
    extra=[]
    if version=="insert":
        for n in range(2,9):
            if fixed is not None and fixed!=n:
                continue
            if n<r and n<=f<=n+(3*n-rs.DIM[n])//3:
                extra.append(n)
                fee+=Fraction(math.perm(f,n)*rs.SIZES[n],math.perm(EXTENDED,n)**3)
    return options,tuple(extra),_up(fee)


def shape(observed):
    counts=[sum(x is not None for x in row) for row in observed]
    return len(counts),sum(counts),counts.count(3)


def agreement(rows,word):
    """Maximum compatible matches over injective assignments of the observed rows."""
    n=len(word)//3
    reachable={0:0}
    for row in rows:
        gain={}
        for t,y in row:
            if word[t]==y:
                b=1<<(t//3)
                gain[b]=gain.get(b,0)+1
        # Rows earning zero can be assigned at the end, as len(rows) <= n.
        if not gain:
            continue
        next_states=reachable.copy()
        for mask,x in reachable.items():
            for b,w in gain.items():
                if not mask&b:
                    next_states[mask|b]=max(next_states.get(mask|b,0),x+w)
        reachable=next_states
    return max(reachable.values())


def _check(rows,q):
    observed=[]
    for row in rows:
        if len(row)!=3:
            raise ValueError("Each row has exactly three roles")
        entry=tuple(None if x is None else _int(x) for x in row)
        if any(x is not None and not 0<=x<q for x in entry):
            raise ValueError("Invalid event ID")
        if any(x is not None for x in entry):
            observed.append(entry)
    return tuple(observed)


@dataclass(frozen=True)
class EventResult:
    detected:bool
    bits:int
    value:int|None
    p:float
    reason:str
    observed:int
    size:int|None=None
    mismatches:int|None=None

    @property
    def data(self):
        return None if self.value is None else self.value.to_bytes(self.bits//8,"big")


class EventCode:
    def __init__(self,key,*,version="c",fixed=None):
        if not isinstance(key,EventKey):
            raise ValueError("Expected EventKey")
        if key.q!=_alphabet(version):
            raise ValueError("Key and event profile have different dictionary sizes")
        self.version=version
        self.fixed=None if fixed is None else _int(fixed)
        plan(0,0,version,fixed)
        self.key=key
        self.watch={}
        for n in range(2,9):
            mapping=[[None]*key.q for _ in range(3)]
            for t,(a,b) in enumerate(intervals(n,version)):
                for loc in range(a,b):
                    mapping[t%3][key.permutations[t%3][loc]]=(t,loc-a)
            self.watch[n]=tuple(map(tuple,mapping))

    def encode(self,data=None,*,n=None):
        slot=number(data)
        fixed=2 if self.version=="a" else self.fixed
        if n is None:
            n=fixed if fixed is not None else max(2,len(data or b""))
        n=_int(n)
        if not 2<=n<=8 or fixed is not None and n!=fixed:
            raise ValueError("Incorrect number of events")
        poly=rs.encode(n,slot,_fields(self.version))
        ids=[self.key.permutations[t%3][a+poly[t]]
             for t,(a,_) in enumerate(intervals(n,self.version))]
        return tuple(tuple(ids[t:t+3]) for t in range(0,len(ids),3))

    def _read(self,observed,n,s,e):
        positions=self.watch[n]
        symbols=[None]*(3*n)
        collided=set()
        rows=[]
        for row in observed:
            votes=[]
            for a,x in enumerate(row):
                if x is None or positions[a][x] is None:
                    continue
                t,y=positions[a][x]
                votes.append((t,y))
                if symbols[t] is not None:
                    collided.add(t)
                symbols[t]=y
            rows.append(votes)
        for t in collided:
            symbols[t]=None
        for slot,poly in rs.recover(n,symbols,_fields(self.version)):
            d=s-agreement(rows,poly)
            if d<=e:
                yield slot,d

    def _exact(self,complete,n):
        """One compatible triple per hidden row, at most four products for S26b.

        The cost must still include all subsets of the unfiltered observations.
        """
        positions=self.watch[n]
        bins=[set() for _ in range(n)]
        for row in complete:
            a,b,c=(positions[i][x] for i,x in enumerate(row))
            if a is None or b is None or c is None:
                continue
            if a[0]+1==b[0] and b[0]+1==c[0]:
                bins[a[0]//3].add((a[1],b[1],c[1]))
        for triples in product(*bins):
            symbols=sum(triples,())
            for slot,poly in rs.recover(n,symbols,_fields(self.version)):
                if symbols==poly:
                    yield slot

    def read(self,rows,*,alpha=.001):
        if not 0<alpha<1:
            raise ValueError("Invalid level")
        observed=_check(rows,self.key.q)
        r,s,f=shape(observed)
        options,extra,cost=full_plan(r,s,f,self.version,self.fixed)
        if not (options or extra) or cost>alpha:
            return EventResult(False,0,None,1.,"insufficient",s)
        hits={(n,slot):d for n,e in options for slot,d in self._read(observed,n,s,e)}
        if extra:
            complete=tuple(row for row in observed if None not in row)
            for n in extra:
                for slot in self._exact(complete,n):
                    # Repeated inputs can witness the very same answer.
                    hits[n,slot]=0
        if len(hits)!=1:
            return EventResult(False,0,None,1.,"conflict" if hits else "outside",s)
        (n,slot),d=next(iter(hits.items()))
        data=extract_bytes(slot)
        value=None if data is None else int.from_bytes(data,"big")
        return EventResult(True,8*len(data or b""),value,cost,
                           "presence" if data is None else "payload",s,n,d)
