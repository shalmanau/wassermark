"""Diagnostic preference of labelled rewrites, never the final unedited holdout."""
from pathlib import Path
import argparse
import hashlib
import json
import statistics
import torch
from research.meaning_ranking.net import tokenizer, Ranker, logits
from wassermark.meaning_models import focus


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def samples(syntax, substitutions, labels):
    for line in syntax.read_text().splitlines():
        obj = json.loads(line)
        yield focus(obj['source'].lower(), obj['edited'].lower(), 0), int(obj['good']), obj['kind']
    y = []
    for line in labels.read_text().splitlines():
        first, values = line.split()
        assert int(first) == len(y)
        y.extend(map(int, values))
    for line, good in zip(substitutions.read_text().splitlines(), y, strict=True):
        op = json.loads(line)['op']
        a, b = ' '.join(op['left']), ' '.join(op['right'])
        old = ' '.join([a, op['old'], b]).strip().lower()
        alt = ' '.join([a, op['new'], b]).strip().lower()
        yield focus(old, alt, 1), good, op['pos']


def report(listed):
    good = [f for f, hit in listed if hit]
    bad = [f for f, hit in listed if not hit]
    if not good or not bad:
        return None
    auc = sum((x>y) + .5*(x==y) for x in good for y in bad) / (len(good)*len(bad))
    top = sorted(listed, key=lambda a: -a[0])
    return dict(n=len(listed), ok=len(good), auroc=round(auc,5),
                top100=sum(y for _,y in top[:100]), bottom100=sum(y for _,y in top[-100:]),
                good_median=round(statistics.median(good),3), bad_median=round(statistics.median(bad),3))


@torch.inference_mode()
def run(base, weights, rows):
    tok = tokenizer(base)
    net = Ranker(base)
    net.restore(weights)
    net.eval()
    out = []
    for pos in range(0,len(rows),32):
        chunk = rows[pos:pos+32]
        margins = logits(net, tok, [x[0] for x in chunk], 'cpu')
        assert torch.isfinite(margins).all()
        out.extend((-f, y, data[-1], kind) for f, (data,y,kind) in zip(margins.tolist(), chunk))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('base','weights','syntax','substitutions','scores'):
        p.add_argument(name, type=Path)
    p.add_argument('--labels', type=Path, default=Path('research/meaning_substitute/window.tsv'))
    a = p.parse_args()
    torch.set_num_threads(1)
    records = list(samples(a.syntax, a.substitutions, a.labels))
    out = run(a.base, a.weights, records)
    a.scores.write_text(json.dumps(out,ensure_ascii=False)+'\n')
    print(json.dumps(dict(sha256={n:digest(getattr(a,n)) for n in ('syntax','substitutions','labels','weights')},
          metrics=[report([(f,ok) for f,ok,h,_ in out if h==head]) for head in range(2)]), indent=2))
