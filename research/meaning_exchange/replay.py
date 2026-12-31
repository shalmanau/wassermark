"""Reproduce the two development diagnostics from public article fragments."""
from pathlib import Path
import json
import sys
import torch

from wassermark.meaning_models import focus
from .check import report, run

HERE = Path(__file__).parent


def rows(dev):
    docs = [json.loads(s)['text'] for s in dev.read_text().splitlines()]
    for line in (HERE/'diagnostic-order.jsonl').read_text().splitlines():
        i, a, n, kind, good, _, _, new = json.loads(line)
        yield focus(docs[i][a:a+n].lower(), new.lower(), 0), int(good), kind
    y = []
    for line in (HERE.parent/'meaning_substitute/window.tsv').read_text().splitlines():
        first, values = line.split()
        assert int(first) == len(y)
        y.extend(map(int, values))
    lex = (HERE/'diagnostic-words.jsonl').read_text().splitlines()
    for line, good in zip(lex, y, strict=True):
        _, left, old, new, right, pos = json.loads(line)
        def render(part):
            return ' '.join([' '.join(left),part,' '.join(right)]).strip().lower()
        yield focus(render(old),render(new),1), good, pos


if __name__ == '__main__':
    dev, folder, weights = map(Path, sys.argv[1:4])
    torch.set_num_threads(1)
    out = run(folder/'tiny2', weights, list(rows(dev)))
    for head in range(2):
        print(report([(f,y) for f,y,h,_ in out if h==head]))
