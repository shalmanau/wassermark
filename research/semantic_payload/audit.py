"""Join the frozen, independently graded prose examples without altering grades."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .transform import VIEWS


EXPECTED = '9f3819e8f9a95960a28bd0da007d00199f60a940a00c0ce375010f1bb6991901'
FIELDS = ('coherent', 'usable', 'major', 'repetitive')


def join(folder, grades):
    raw = grades.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError('independent grade snapshot changed')
    ratings = json.loads(raw)
    ids = {r['id'] for r in ratings}
    layout = json.loads((folder/'layout.json').read_text())
    if ids != set(range(24)) or len(ratings) != 24 or len(layout) != 24:
        raise ValueError('missing or duplicated audit rows')
    summary = {}
    for view in VIEWS:
        part = [r for r in ratings if layout[r['id']][0] == view]
        if len(part) != 6 or not all(type(r[k]) is bool for r in part for k in FIELDS):
            raise ValueError('bad audit encoding')
        counts = {k: sum(r[k] for r in part) for k in FIELDS}
        valid = sum(r['coherent'] and r['usable'] and not r['major'] for r in part)
        summary[view] = dict(n=len(part), valid=valid, **counts)
    gate = dict(original=summary['A']['valid'] >= 5, translated=summary['RU']['valid'] >= 4)
    return dict(sha256=EXPECTED, layout=layout, results=summary, gate=gate)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--grades', type=Path, default=Path(__file__).with_name('grades.json'))
    args = parser.parse_args()
    args.dest.write_text(json.dumps(join(args.folder, args.grades), indent=2)+'\n')
