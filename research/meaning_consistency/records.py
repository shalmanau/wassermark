"""Reconstruct the lex subset without depending on scratch Python modules."""
from collections import Counter
import hashlib
import json
from pathlib import Path


PROJECT = Path(__file__).parent
FILES = ('judge.jsonl','t5_scores.jsonl','judge_transfer.json','teacher/scores.jsonl')


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def read_lines(path):
    with open(path) as f:
        yield from map(json.loads,f)


def text_rows(path):
    rows = [dict(id=i,**r) for i,r in enumerate(read_lines(path/'judge.jsonl')) if r['kind']=='lex']
    assert len(rows)==len({(r['s'],r['t']) for r in rows})==1412
    assert len({r['s'] for r in rows})==119
    assert len({r['doc'] for r in rows})==6
    return rows


def summary(rows):
    by_doc = Counter(r['doc'] for r in rows)
    by_source = {key:len({r['s'] for r in rows if r['doc']==key}) for key in by_doc}
    return dict(pairs=len(rows), source=len({r['s'] for r in rows}), docs=by_doc, unique_sources=by_source)


def labels(path, blind=False):
    """The blind selectors load T5 and S94 only. Qwen enters at final reporting."""
    raw = {i:fwd for i,fwd,_ in read_lines(path/'t5_scores.jsonl')}
    original = {r['s']:raw[i] for i,r in enumerate(read_lines(path/'judge.jsonl')) if r['kind']=='control'}
    align = json.loads((path/'judge_transfer.json').read_text())
    rows = {r['id']:r for r in text_rows(path)}
    sources={}
    for i,r in rows.items():
        r.update(fwd=raw[i]-original[r['s']], align=min(align[str(i)]),
                 sid=sources.setdefault(r['s'],len(sources)), nwords=len(r['s'].split()))
    if not blind:
        for v in read_lines(path/'teacher/scores.jsonl'):
            if v['i'] in rows and v['metric'] in ('same','smooth'):
                rows[v['i']][v['metric']] = v['value']
        assert all('same' in r and 'smooth' in r for r in rows.values())
    return rows


def attach(path,report,blind=False):
    evidence = json.loads(report.read_text())
    assert evidence['inputs']['judge.jsonl']==checksum(path/'judge.jsonl')
    rows=labels(path,blind)
    assert list(rows)==[r['id'] for r in evidence['rows']]
    for item in evidence['rows']:
        rows[item['id']].update(item)
    return rows
