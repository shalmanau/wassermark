"""Cross-check S89, all S97 tables, free retellings and per-message read traces."""
import csv
import hashlib
from itertools import product
import json

from research.meaning_joint.codec import SEEDS
from wassermark.abstract_code import split
from .cost_table import summarize as timing_rows
from .data import PROJECT
from .extended import DEPTHS
from .measure import JOINT
from .quality_stats import summarize as quality_rows
from .reader import MODES
from .stats import summary


def check_table(name, groups, identifiers=('depth', 'bits', 'method')):
    entries = list(csv.DictReader((PROJECT / name).read_text().splitlines()))
    assert len(entries) == len(groups)
    for row, (key, counts) in zip(entries, sorted(groups.items()), strict=True):
        assert tuple(row.pop(k) for k in identifiers) == tuple(map(str, key))
        for field, value in row.items():
            if field == 'approved_pair' and key[2] in ('one', 'full'):
                assert value == ''
            else:
                assert int(value) == counts[field], (name, key, field)


def check_additional(known):
    free = json.loads((PROJECT / 'free.json').read_text())['records']
    supplied = json.loads((PROJECT / 'retold.json').read_text())
    assert set(supplied) == set(known['samples']) == {r['id'] for r in free}
    assert len(free) == len(supplied)
    for r in free:
        text = supplied[r['id']]
        sample = known['samples'][r['id']]
        assert hashlib.sha256(text.encode()).hexdigest() == r['sha256']
        assert r['mode'] == sample['mode'] and len(split(text)) == r['after']
        assert r['correct'] == (r['answer'] == f"{sample['value']:02x}")
    times = json.loads((PROJECT / 'index_cost.json').read_text())['articles']
    raw = [r for article in times for r in timing_rows(article)]
    expected = [{k: str(v) for k, v in r.items()} for r in raw]
    assert expected == list(csv.DictReader((PROJECT / 'index_cost.csv').read_text().splitlines()))
    quality = json.loads((PROJECT / 'quality.json').read_text())
    for name, by_doc in [('quality.csv', False), ('quality_articles.csv', True)]:
        check_table(name, dict(quality_rows(quality, by_doc)), ('bits', 'k', 'pool', 'document'))
    print('Retellings, timing and quality records checked', len(free), len(raw), len(quality['records']))


def index(data, modes, depths=(4,)):
    rows = data['records']
    keyed = {(r.get('depth',data.get('depth',4)), r['bits'],r['mode'],r['id'],r['seed']):r for r in rows}
    keys = ('ru-2382','ru-3029','ru-3546','ru-3633')
    assert set(keyed) == set(product(depths,(4,8),modes,keys, SEEDS))
    assert len(keyed) == len(rows)
    return keyed


def old_trace(record, ch):
    s = record['trace'][ch]
    if len(record['masks'])==256:
        return s
    return ''.join(f'0{c}' if c in '0123456789abcdef' else c*2 for c in s)


def check_s89(known):
    for bits, name in [(4,'editor_run.json'),(8,'byte.json')]:
        for article in json.loads((JOINT/name).read_text())['articles']:
            rows = article['pools']['full']['records'] if bits==4 else article['records']
            for row in rows:
                if row['method']!='pair' or row.get('check',7)!=7:
                    continue
                new = known[(4,bits,'s89',article['id'],row['seed'])]
                assert new['masks']==row['masks']
                for prior,current in [('clean','clean'),('mt','mt'),('back','aligned')]:
                    assert old_trace(row,prior) == new['trace'][current], (article['id'],bits,prior)


def check_primary():
    data = json.loads((PROJECT/'known.json').read_text())
    check_table('known.csv', summary(data))
    known = index(data,MODES+('s89',))
    check_s89(known)
    for key,sample in data['samples'].items():
        choices = [known[(4,4,mode,key,SEEDS[0])] for mode in ('strict','last','pivot')]
        mode,v,code = next((r['mode'],v,m) for r in choices for v,m in enumerate(r['masks']) if m>=0)
        assert (sample['mode'],sample['value'],sample['code']) == (mode,v,code)
    print('Primary S97 and S89 checked',len(known))
    return data,known


def check_extended(known):
    data = json.loads((PROJECT/'extended.json').read_text())
    check_table('extended.csv', summary(data))
    extra = index(data,('strict','last','skip','safe'),DEPTHS)
    for k,row in extra.items():
        if k not in known:
            continue
        prior = known[k]
        assert row['masks']==prior['masks']
        for view in ('clean','mt','back'):
            assert row['trace'][view]==prior['trace'][view]
    print('Extended runs checked', len(extra))
    return data


def check_external(data,name,modes,depths):
    extra = json.loads((PROJECT/name).read_text())
    check_table(name.replace('.json', '.csv'), summary(data, extra))
    index(extra,modes,depths)
    print('External channel checked',name,len(extra['records']))



def check_preselection(primary,filename,reference):
    old=index(primary,reference,DEPTHS if 'strict' in reference else (4,8))
    data=json.loads((PROJECT/filename).read_text())
    check_table(filename.replace('.json', '.csv'), summary(data))
    for k,row in index(data,('safe',),(4,8)).items():
        previous=old[k]
        changes=dict(added=0,lost=0,changed=0)
        for before,after in zip(previous['masks'],row['masks'],strict=True):
            changes['added']+=int(before<0 and after>=0)
            changes['lost']+=int(before>=0 and after<0)
            changes['changed']+=int(before>=0 and after>=0 and before!=after)
        assert changes==row['comparison']
        assert row['stats'].get('guarantee',0)==row['stats'].get('sent',0)
    print('Boundary comparison checked',filename,len(data['records']))
    return data

def main():
    data,known = check_primary()
    check_external(data,'beam.json',MODES,(4,))
    results = check_extended(known)
    check_external(results,'extended_beam.json',('strict','last','skip','safe'),DEPTHS)
    constrained=check_preselection(results,'boundary.json',('strict','last','skip','safe'))
    check_preselection(constrained,'quote.json',('safe',))
    check_additional(data)


if __name__=='__main__':
    main()
