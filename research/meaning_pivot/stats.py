"""Static trace validation and report summaries, without model weights."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

from .data import PROJECT


def summarize(row):
    n = 1 << row['bits']
    assert len(row['masks']) == n
    assert all(len(s)==2*n for s in row['trace'].values())
    edits = row['stats'].get('edits_sent',0) if 'reader_mode' in row else row['edits']
    total = Counter(trials=n, documents=1, edits=edits)
    total['guarantee'] = row['stats'].get('guarantee',0)
    total['identical'] = row['stats'].get('identical', row['stats'].get('identical_triple',0))
    total['fully_cyclic'] = row['stats'].get('fully_cyclic', row['stats'].get('all_cycles',0))
    total['postfilter_refusal'] = row['stats'].get('postfilter_refusal',0)
    for value, code in enumerate(row['masks']):
        sent = code >= 0
        total['sent'] += int(sent)
        if sent:
            assert code < (1 << 30)
            total['selected_edits'] += sum(bool((code>>(2*i)) & 3) for i in range(15))
        hits = set()
        for ch, trace in row['trace'].items():
            mark = trace[value*2:value*2+2]
            assert (mark=='--') == (not sent)
            if not sent:
                continue
            if mark == '!!':
                total[ch+'_no_form'] += 1
            elif mark == '..':
                total[ch+'_refusal'] += 1
            elif int(mark,16) == value:
                hits.add(ch)
                total[ch] += 1
            else:
                assert int(mark,16) < n
                total[ch+'_wrong'] += 1
        total['pair'] += int({'clean','mt'} <= hits)
        total['triple'] += int({'clean','mt','back'} <= hits)
    for key in ('sent','pair','triple'):
        assert total[key] == row['stats'].get(key,0)
    assert total['selected_edits']==total['edits']
    assert total['sent']+row['stats'].get('sender_refusal',0)==n
    if row['mode']=='safe':
        assert total['sent']==total['triple']==total['identical']
    return total


def external(row, main):
    n = 1 << row['bits']
    assert len(row['trace'])==n*2
    total=Counter(trials=n, documents=1)
    for value, code in enumerate(main['masks']):
        mark = row['trace'][2*value:2*value+2]
        assert (mark=='--') == (code < 0)
        if code < 0:
            continue
        total['sent'] += 1
        hit = mark==f'{value:02x}'
        total['correct'] += int(hit)
        total['reader_refusal'] += int(mark in ('!!','..'))
        total['wrong'] += int(not hit and mark not in ('!!','..'))
        total['triple_correct'] += int(hit and all(
            main['trace'][ch][2*value:2*value+2]==mark for ch in ('clean','mt','back')))
    for key in ('sent','correct','reader_refusal','wrong','triple_correct'):
        assert total[key]==row['stats'].get(key,0)
    return total


def summary(data, extra=None):
    records = data['records']
    groups = defaultdict(Counter)
    if extra:
        ref = {(r.get('depth',data.get('depth',4)), r['id'],r['seed'],r['mode'],r['bits']):r for r in records}
        records = extra['records']
    for row in records:
        depth = row.get('depth',data.get('depth',4))
        key = (depth, row['bits'], row['mode'])
        if extra:
            primary = ref[(depth,row['id'],row['seed'],row['mode'],row['bits'])]
            groups[key].update(external(row,primary))
        else:
            groups[key].update(summarize(row))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path,nargs='?',default=PROJECT/'known.json')
    parser.add_argument('--external',type=Path)
    args = parser.parse_args()
    data = json.loads(args.report.read_text())
    extra = json.loads(args.external.read_text()) if args.external else None
    groups = summary(data, extra)
    keys = ['trials','sent','pair','triple','edits','guarantee','identical','fully_cyclic',
            'postfilter_refusal','clean','mt','back','aligned']
    keys += [ch+'_'+k for ch in ('clean','mt','back','aligned') for k in ('no_form','refusal','wrong')]
    if 'aligned' not in data['records'][0]['trace']:
        keys=[key for key in keys if not key.startswith('aligned')]
    if extra:
        keys = ['trials','sent','correct','reader_refusal','wrong','triple_correct']
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['depth','bits','method',*keys])
    for key in sorted(groups):
        out.writerow([*key, *(groups[key][k] for k in keys)])


if __name__ == '__main__':
    main()
