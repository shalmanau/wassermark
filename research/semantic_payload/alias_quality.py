"""Combine independent quality labels with frozen view names after submission."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


FIELDS = ('coherent', 'usable', 'major', 'repetitive')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def combine(work):
    blind = work/'blind'
    grade_file = blind/'grades.json'
    labels = json.loads(grade_file.read_bytes())
    views = json.loads((work/'correspondence.json').read_bytes())
    answers = json.loads((blind/'input.json').read_bytes())
    ids = list(range(len(views)))
    if sorted(row['id'] for row in labels) != ids or [row['id'] for row in answers] != ids:
        raise ValueError('incomplete quality file')
    report = {}
    seen = {}
    for item in labels:
        if not all(type(item[k]) is bool for k in FIELDS):
            raise ValueError('expected boolean grades')
        source, mode = views[item['id']]
        seen.setdefault(source, set()).add(mode)
        grade = report.setdefault(mode, dict(n=0, good=0, **dict.fromkeys(FIELDS,0)))
        grade['n'] += 1
        grade['good'] += int(item['coherent'] and item['usable'] and not item['major'])
        for field in FIELDS:
            grade[field] += int(item[field])
    if set(len(x) for x in seen.values()) != {len(report)}:
        raise ValueError('incomplete source blocks')
    return dict(input=sha(blind/'input.json'), grades=sha(grade_file), stats=report)


if __name__ == '__main__':
    data = combine(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(data, indent=2)+'\n')
    print(data['stats'])
