"""Freeze an unlabeled set of actual English responses before a model translation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def packet(work, folder):
    if folder.exists():
        raise FileExistsError('do not replace the frozen packet')
    folder.mkdir()
    groups = json.loads((work/'chosen.json').read_text())['groups']
    excluded = {int(key.split('-')[0]) for key, _ in
                json.loads((work/'correspondence.json').read_text())}
    rng = np.random.default_rng(221845)
    selected = []
    for start in range(0, 24, 8):
        pool = sorted(set(range(start, start+8))-excluded)
        selected.extend(map(int, rng.choice(pool, 4, replace=False)))
    rng.shuffle(selected)
    rows = []
    keys = []
    for j, i in enumerate(selected):
        group = groups[i]
        key = f"{i}-{group['selection']['Pair8']}"
        keys.append(key)
        rows.append(dict(id=j, text=group['release'][key]))
    (work/'language_ids.json').write_text(json.dumps(keys)+'\n')
    path = folder/'source.json'
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False)+'\n')
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    print(packet(Path(sys.argv[1]), Path(sys.argv[2])))
