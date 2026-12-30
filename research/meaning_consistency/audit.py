"""Recompute rankings, all comparison tables and the blind sample without model assets."""
import csv
from io import StringIO
import json

from .compare import documents, machine, review
from .discrimination import compare_class
from .capacity import per_document
from .records import PROJECT


def recover(scores,controls):
    assert scores['inputs']['judge.jsonl']==controls['inputs']['judge.jsonl']
    rows={}
    for a,b in zip(scores['rows'],controls['rows'],strict=True):
        assert a['id']==b['id']
        r={**a,**b}
        assert not(r['exact'] and r['signal'])
        if r['exact_tokens']:
            assert r['exact'] and r['a']==r['c'] and r['b']==r['d']
        rows[r['id']]=r
    assert len(rows)==scores['corpus']['pairs']==1412
    assert len({r['sid'] for r in rows.values()})==scores['corpus']['source']==119
    return rows


def verify(name,records):
    stream=StringIO()
    out=csv.DictWriter(stream,fieldnames=records[0].keys(),lineterminator='\n')
    out.writeheader()
    out.writerows(records)
    assert (PROJECT/name).read_text()==stream.getvalue(),name
    print(name,len(records))


def main():
    report=json.loads((PROJECT/'scores.json').read_text())
    baseline=json.loads((PROJECT/'controls.json').read_text())
    rows=recover(report,baseline)
    results,log=review(rows,PROJECT/'ratings.json',raw=False)
    verify('machine.csv',machine(rows))
    verify('articles.csv',documents(rows))
    verify('discrimination.csv',compare_class(rows))
    verify('capacity.csv',per_document(rows))
    verify('review.csv',results)
    verify('assignments.csv',log)


if __name__=='__main__':
    main()
