"""S28: test distinct event mentions and their publicly visible co-occurrences.

This experimental reader is separate from the routed detector. The joint test
preserves the S26b decision at 0.1% and 1%. It does not certify possession or
the truth of any sentence, even when all exact rows survive the parser.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import re

from . import event_extra as lex
from . import event_polynomial as rs
from .entities import normalize
from .event_code import EventCode, EventKey, extract_bytes, full_plan, shape

WORD = re.compile(r"[^\W\d_]+")
Q = lex.Q
Node = tuple[int, int]
Row = tuple[int | None, int | None, int | None]


@dataclass(frozen=True)
class Evidence:
    rows: tuple[Row, ...]
    nodes: frozenset[Node]


@dataclass(frozen=True)
class LinkPlan:
    evidence: Evidence
    links: bool
    n: int
    sizes: tuple[int, ...]
    assignments: int
    price: float  # Additional test alone.
    base_price: float  # Upper bound, tightened for a duplicate-only shape.
    total: float  # Joint upper bound. No key needed for any of the three.


@dataclass(frozen=True)
class LinkResult:
    detected: bool
    size: int | None
    data: bytes | None
    p: float
    source: str
    binding: str

    @property
    def bits(self):
        return 8*len(self.data or b"")

    @property
    def value(self):
        return None if self.data is None else int.from_bytes(self.data, "big")


def observe(text: str) -> Evidence:
    rows = lex.extract(text)
    aliases = lex.aliases()
    nodes = frozenset(aliases[x] for x in WORD.findall(normalize(text)) if x in aliases)
    return Evidence(rows, nodes)


def _members(row):
    return [(role, x) for role, x in enumerate(row) if x is not None]


def count_assignments(n: int, evidence: Evidence) -> int:
    """Count injective placements per role subject to all positive links."""
    parents = {node:node for node in evidence.nodes}

    def find(v):
        while parents[v] != v:
            parents[v] = parents[parents[v]]
            v = parents[v]
        return v

    for row in evidence.rows:
        values = _members(row)
        if len(values) >= 2:
            u = find(values[0])
            for v in values[1:]:
                parents[find(v)] = u

    components = {}
    counts = [0,0,0]
    for v in parents:
        role = v[0]
        counts[role] += 1
        roles = components.setdefault(find(v), set())
        if role in roles:
            return 0
        roles.add(role)
    nontrivial = [c for c in components.values() if len(c) >= 2]
    if len(nontrivial)>n or max(counts)>n:
        return 0
    ways = math.perm(n,len(nontrivial))
    for role, size in enumerate(counts):
        linked = sum(role in c for c in nontrivial)
        ways *= math.perm(n-linked, size-linked)
    return ways


def _up(fraction):
    return math.nextafter(float(fraction),math.inf) if fraction else 0.


def public_plan(text: str, *, links: bool=True) -> LinkPlan:
    """Pre-key support and debit for one mode. Never pick a mode by a hit."""
    e = observe(text)
    sizes = tuple(sum(r==a for r,_ in e.nodes) for a in range(3))
    n = max(sizes)
    r,s,f = shape(e.rows)
    base = full_plan(r,s,f,"insert")[2]
    ways = 0
    price = 0.
    if 2 <= n <= 8 and 3*n-len(e.nodes) <= 2:
        ways = (count_assignments(n,e) if links else
                math.prod(math.perm(n,m) for m in sizes))
        price = _up(Fraction(rs.SIZES[n]*ways, math.prod(math.perm(Q,m) for m in sizes)))
        if (r,s,f)==(2,5,1) and len(e.nodes)==4:
            # At least one duplicated role value. Only two possible omissions
            # can leave distinct values in each role, no exact length-3 hit.
            base = _up(Fraction(2*math.factorial(2)*rs.SIZES[2], math.perm(Q,2)**2))
    total = math.nextafter(math.fsum((base,price)),math.inf) if base and price else base or price
    return LinkPlan(e,links,n,sizes,ways,price,base,total)


def _internal_slot(plan: LinkPlan, book: EventCode):
    """Exact erasures-only inversion through the known disjoint intervals."""
    n = plan.n
    positions = book.watch[n]
    symbols = [None]*(3*n)
    location = {}
    for role, x in plan.evidence.nodes:
        pos = positions[role][x]
        if pos is None:
            return None
        t,y = pos
        if symbols[t] is not None:
            return None
        symbols[t] = y
        location[role,x] = t//3
    if plan.links:
        for row in plan.evidence.rows:
            if len({location[u] for u in _members(row)})>1:
                return None
    for slot, poly in rs.recover(n,symbols,rs.INSERT_PRIME):
        if all(y is None or y==poly[i] for i,y in enumerate(symbols)):
            return slot
    return None


def binding_status(evidence: Evidence, target: tuple[Row, ...]) -> str:
    """Mechanical evidence only. A complete row need not be a true relation."""
    owner = {node:j for j,row in enumerate(target) for node in _members(row)}
    linked = 0
    for row in evidence.rows:
        members = _members(row)
        known = {owner[v] for v in members if v in owner}
        if len(known)>1:
            return "conflicting_rows"
        linked += len(members)>=2
    if not evidence.nodes <= owner.keys():
        return "other_values"
    if set(target) <= set(evidence.rows):
        return "all_rows"
    return "partial_links" if linked else "unlinked"


class LinkReader:
    """Use one fixed mode per experiment. Use inventory-only as a control."""
    def __init__(self, key: EventKey, *, links: bool=True):
        self.book = EventCode(key,version="insert")
        self.links = links

    def detect(self, text: str, *, alpha: float=.001, standalone: bool=False) -> LinkResult:
        if not 0<alpha<1:
            raise ValueError("Invalid level")
        plan = public_plan(text,links=self.links)
        charge = plan.price if standalone else plan.total
        no = LinkResult(False,None,None,1.,"none","not_read")
        if not 0<charge<=alpha:
            return no
        source = "links" if self.links else "inventory"
        legacy = None if standalone else self.book.read(plan.evidence.rows,alpha=alpha)
        if legacy is not None and legacy.detected:
            n, data, source = legacy.size, legacy.data, "s26b"
        else:
            if not plan.assignments:
                return no
            slot = _internal_slot(plan,self.book)
            if slot is None:
                return no
            n, data = plan.n, extract_bytes(slot)
        binding = binding_status(plan.evidence,self.book.encode(data,n=n))
        return LinkResult(True,n,data,charge,source,binding)
