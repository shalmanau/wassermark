"""Reproducible, source-disjoint CLINC150 subset. No held-out rows on screen."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import numpy as np

from .reader import canonical
from .span_text import render


COMMIT = '828f8093932c8fe6ca7936c3d2e52903b1c523de'
CHECKSUM = {
    'domains.json': 'b947b579d3b8e74b06f93b01083d8efaff2888b43a3e362533bd88a6e1211b3a',
    'data_full.json': '36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0',
}


def verified(root, name):
    raw = (root/name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != CHECKSUM[name]:
        raise ValueError(f'wrong CLINC file {name}')
    return raw.decode('utf-8')


def section(raw, name):
    point = re.search(r'"'+name+r'"\s*:\s*\[', raw)
    if point is None:
        raise ValueError(f'unknown partition {name}')
    data, _ = json.JSONDecoder().raw_decode(raw, point.end()-1)
    return data


def allowed(text):
    return (0 < len(canonical(text).split()) <= 20
            and not re.search(r'(https?://|www\.|\S+@\S+|\d{6})', text.lower()))


def partition(root, *, heldout=False):
    domains = json.loads(verified(root, 'domains.json'))
    names = [key for domain in domains.values() for key in domain[:11]]
    if len(set(names)) != 110 or len(names) != 110:
        raise ValueError('unexpected label set')
    raw = verified(root, 'data_full.json')
    seen = set()
    parts, report = {}, {}
    for part in ('train', 'val')+(('test',) if heldout else ()):
        keep = {'train': 16, 'val': 2, 'test': 4}[part]
        lookup = {name: [] for name in names}
        duplicates, invalid = 0, 0
        for i, (text, label) in enumerate(section(raw, part)):
            z = canonical(text)
            if z in seen:
                duplicates += 1
                continue
            seen.add(z)
            if label not in lookup:
                continue
            if not allowed(text):
                invalid += 1
                continue
            lookup[label].append((i, text))
        minimum = min(map(len, lookup.values()))
        if minimum < keep:
            raise ValueError(f'insufficient distinct data {part}, minimum {minimum}')
        chosen = [lookup[k][:keep] for k in names]
        report[part] = dict(minimum=minimum, duplicates_all=duplicates, invalid=invalid,
                            indices=[[i for i, _ in row] for row in chosen])
        parts[part] = np.array([[x for _, x in row] for row in chosen], dtype=object).reshape(10,11,keep)
    return parts, report


def balanced(heldout):
    rng = np.random.default_rng(221802 if heldout else 221801)
    return np.vstack([np.stack([rng.permutation(11) for _ in range(10)], axis=1)
                      for _ in range(2 if heldout else 1)])


def documents(rows, heldout):
    out = []
    for i, plan in enumerate(balanced(heldout)):
        idx = 2*(i//11)
        query = list(rows[np.arange(10), plan, idx])
        row = dict(plan=plan.tolist(), query=query, Clean=render(query))
        if heldout:
            sibling = list(rows[np.arange(10), plan, idx+1])
            row.update(Sibling=render(sibling), sibling_query=sibling)
        out.append(row)
    return out
