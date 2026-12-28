"""Reconcile visible outputs, exposure order and public D3 summaries without texts."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer


def summarize(path, tokenizer):
    stats = json.loads((path/'results.json').read_text())
    for row in stats['rows']:
        src = path/f"{row['index']}-{row['mode']}.json"
        data = json.loads(src.read_text())
        events = data['events']
        positions = [e['position'] for e in events]
        visible = len(data['ids'])
        stride = 2 if row['mode'] == 'slots' else 1
        if (len(positions) != len(set(positions)) or len(events) != row['computed']
                or set(e['step'] for e in events) != set(range(stride, row['calls']+1, stride))
                or data['text'] != row['text'] or data['eos'] != row['eos']
                or tokenizer.decode(data['ids']) != row['text']
                or visible != row['length'] or row['seconds'] != data['seconds']):
            raise ValueError(f'Corrupt summary in {src}')
        out = {}
        count = Counter()
        for event in events:
            j = event['position']
            if event['ready'] != all(i in out for i in range(j)):
                raise ValueError('Incorrect prefix availability')
            out[j] = event['token']
            if j < visible:
                count[event['step']] += 1
        if [out[j] for j in range(visible)] != data['ids']:
            raise ValueError('Incorrect output order')
        if data['eos'] and out[visible] not in (151643, 151645):
            raise ValueError('Incorrect EOS')
        ready = sum(e['ready'] and e['position'] < visible for e in events)
        if ready != row['ready']:
            raise ValueError('Incorrect ready count')
        row['additional'] = sum(n-1 for n in count.values())
        row['simultaneous'] = sum(n for n in count.values() if n > 1)
        row['text_sha256'] = hashlib.sha256(row.pop('text').encode()).hexdigest()
    if len(stats.get('profiles', [])) < 2:
        stats.setdefault('shuffle_prompt', path.name == 'check')
        stats.setdefault('no_thinking', path.name == 'check')
    return stats


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('parts', nargs='+')
    args = p.parse_args()
    tok = Tokenizer.from_file(str(args.tokenizer))
    for part in args.parts:
        summary = summarize(args.root/part, tok)
        print(part, len(summary['rows']), sum(x['calls'] for x in summary['rows']),
              round(sum(x['seconds'] for x in summary['rows']), 2))
        stem = 'slots' if summary.get('profiles') == ['slots'] else Path(part).name
        (args.out/(stem+'.json')).write_text(json.dumps(summary, indent=2)+'\n')
