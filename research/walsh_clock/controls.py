"""Cross-check all shared R2S and R2L B5 long controls without exposing text."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def common(r2s, r2l, report):
    ms, ml = [json.loads((d/'run.json').read_text()) for d in (r2s, r2l)]
    if not (ml['long']==ms['system'] and ms['data']==ml['data']['sha256']
            and all(ms[k]==ml[k] for k in ('temp', 'top', 'limit', 'keys', 'threshold', 'subblock'))):
        raise ValueError('Different control profiles')
    check = json.loads(report.read_text())
    out = {}
    for family in ('ar', 'fast'):
        files = [folder / (family+'.jsonl') for folder in (r2s, r2l)]
        if digest(files[0]) != check['sha256'][family]:
            raise ValueError('Input mismatch with S5 report')
        a, b = [[row for row in map(json.loads, path.read_text().splitlines())
                 if row.get('instruction','long')=='long' and row['arm']=='plain'] for path in files]
        fields = ('source', 'seed', 'key', 'ids', 'text', 'forwards', 'decisions', 'prompt_tokens', 'tokens')
        if len(a) != 6 or len(b) != 6:
            raise ValueError('Missing control')
        out[family] = dict(n=6, r2s=digest(files[0]), r2l=digest(files[1]),
                           matches={k:sum(r[k]==s[k] for r,s in zip(a,b)) for k in fields})
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('r2s', 'r2l', 'report', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(common(args.r2s, args.r2l, args.report), indent=2)+'\n')
