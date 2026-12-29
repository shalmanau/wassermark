"""One blinded comparison on the three permissioned, fictitious paragraphs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from wassermark.prose_topics import _fold
from .legacy import _occurrences, topics

HERE = Path(__file__).parent
RUBRIC = """# Проверка указателя

Открыть только этот файл и items.json. Для каждого абзаца независимо оценить каждое предложенное слово как элемент небольшого предметного указателя к нему. Не считать, что все слова обязательно должны войти в один указатель. Место в списке значения не имеет. При сомнениях 0.

Две цифры 0/1 по порядку.

1. В тексте есть соответствующее по смыслу нарицательное существительное именно в этой начальной форме. Не собственное имя, не сокращение, не глагол, не выдуманное слово, не искажённая лемма. Для существительного только во множественном числе нормальным считаем именительный множественного.
2. Оно помогло бы читателю найти абзац по теме. Это одна из содержательных тем, не случайная деталь и не слишком общее слово. При нуле по первому пункту ставить ноль и по второму.

В grades.json рядом записать список объектов вида {"id":1, "grades":["11","10","00"], "note":"..."} по одному на исходный абзац. В grades по одной паре цифр на каждое слово в данном порядке. Кратко указать причину для ошибки первого типа.
"""


def packet():
    rng = random.Random(57001)
    rows = json.loads((HERE/'fiction.json').read_text())
    payload, orders = [], {}
    for d in rows:
        t = d['text']
        ranked = topics(t)
        forms = {_fold(w): w for w in ranked}
        first = list(dict.fromkeys(forms[_fold(w)] for _, _, w, _ in _occurrences(t) if _fold(w) in forms))
        selected = list(dict.fromkeys(ranked[:6]+first[:6]))
        extra = [x for x in ranked if x not in selected]
        rng.shuffle(extra)
        selected.extend(extra[:12-len(selected)])
        rng.shuffle(selected)
        orders[d['id']] = dict(ranked=ranked[:6], first=first[:6])
        payload.append(dict(id=d['id'], text=t, words=selected))
    return payload, orders


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')


def check(grades):
    data, orders = packet()
    assert sorted(d['id'] for d in grades) == sorted(d['id'] for d in data)
    metrics = []
    for row in data:
        i = row['id']
        g = next(d for d in grades if d['id']==i)
        scores = dict(zip(row['words'], g['grades'], strict=True))
        assert set(scores.values()) <= {'00','10','11'}
        hits = {name:sum(scores[t]=='11' for t in values)
                for name,values in orders[i].items()}
        metrics.append(dict(id=i, **hits, invalid=[k for k,v in scores.items() if v=='00'],
                            n=len(scores), total=sum(v=='11' for v in scores.values())))
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--check', action='store_true')
    a = parser.parse_args()
    if a.check:
        grades = json.loads((a.folder/'grades.json').read_text())
        result = check(grades)
        print(result)
        save(HERE/'reviews.json', dict(grades=grades, summary=result))
    else:
        a.folder.mkdir(parents=True, exist_ok=True)
        (a.folder/'RUBRIC.md').write_text(RUBRIC)
        save(a.folder/'items.json',packet()[0])


if __name__ == '__main__':
    main()
