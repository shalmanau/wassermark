"""Generate and validate the first S51-B audit without measuring sentence length."""
import argparse
import json
from pathlib import Path
import random

from research.auto_rewrite.workload import SCIENCE

HERE = Path(__file__).parent
JUDGES = ('coord', 'methods', 'diffusion')
WIDTHS = ('one', 'two', 'three')
RUBRIC = """# S51-B · независимый допуск формулировок

Читать только этот файл и items.json своей части. Вы не видите расчётов, автора исходной версии и сделанного выбора. Оценивать содержание по исходному ответу, не по предполагаемому решению задачи.

Для каждого документа A, B сравнить source и список facts. В sources номера исходных предложений для каждой мысли с единицы. В coverage ставить 1, если все исходные утверждения и оговорки сохранены без добавления и без повторного счёта факта, и 0 при сомнении. Исправление очевидной опечатки и однократное отражение пересказанного дважды факта допустимы. Не считать эпитет, второе название или условие отдельно от мысли. В note отметить потерю, добавление, дубль или проблему исходника.

Для каждой строки items оценить вариант чтения мыслей first…last включительно (с единицы), в соседстве остальных мыслей данного документа. Grade — четыре цифры 0/1 по порядку.

1. В точности эти мысли и оговорки в том же порядке, без потери и добавления. Не требовать исправлять ошибки исходника.
2. Ясный, естественный и грамматически правильный английский.
3. Хватает соседних мыслей, все ссылки и местоимения ясны, не нужно менять фразы вокруг или конкретным образом объединять их.
4. Нет лишних повторов, искусственной растяжки и механического перечисления. Учитывать соседние мысли и громоздкость.

При сомнении 0. Не отбрасывать все фразы из-за общей ошибки списка. Не редактировать текст. Краткое замечание в note полезно при нуле. Формат вывода в grades.json рядом, все id своей части по одному разу.

{"documents":{"A":{"coverage":1,"note":""},"B":{"coverage":0,"note":"..."}},"items":[{"id":7,"grade":"1111","note":""}]}
"""


def data():
    return {int(i): d for i, d in json.loads((HERE / 'edits.json').read_text()).items()}


def records():
    src = HERE.parent / 'auto_rewrite' / 'external_sources.jsonl'
    return {d['id']: d for d in map(json.loads, src.read_text().splitlines()) if d['id'] in (3, 15)}


def packets():
    edits, rows = data(), records()
    rng = random.Random(5100201)
    order = sorted(rows)
    rng.shuffle(order)
    names = dict(zip(order, 'AB', strict=True))
    docs, entries = {}, []
    for doc in order:
        e, r = edits[doc], rows[doc]
        docs[names[doc]] = dict(source=r['text'], **{k: e[k] for k in ('facts', 'sources', 'note')})
        for w, key in enumerate(WIDTHS, 1):
            assert len(e[key]) == len(e['facts']) - w + 1
            for start, phrase in enumerate(e[key]):
                if phrase:
                    entries.append((doc, start, w, phrase))
    rng.shuffle(entries)
    p = {j: dict(question=SCIENCE[3][1], documents=docs, items=[]) for j in JUDGES}
    mapping = {}
    for i, (doc, start, w, phrase) in enumerate(entries):
        mapping[i] = doc, start, w
        p[JUDGES[i % len(JUDGES)]]['items'].append(
            dict(id=i, document=names[doc], first=start+1, last=start+w, text=phrase))
    return p, mapping, names


def check(run):
    p, mapping, names = packets()
    assert set(run) == set(p)
    for judge, grades in run.items():
        assert sorted(grades['documents']) == ['A', 'B']
        for d in grades['documents'].values():
            assert d['coverage'] in (0, 1) and isinstance(d['note'], str)
        assert sorted(i['id'] for i in grades['items']) == sorted(i['id'] for i in p[judge]['items'])
        for item in grades['items']:
            assert len(item['grade']) == 4 and set(item['grade']) <= set('01')
            assert isinstance(item['note'], str)
    return ({i: sum(run[j]['documents'][c]['coverage'] for j in p) for i, c in names.items()},
            {mapping[g['id']]: g['grade'] for j in p for g in run[j]['items']})


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.check:
        run = {j: json.loads((args.folder / j / 'grades.json').read_text()) for j in JUDGES}
        votes, grades = check(run)
        print(votes, sum(g == '1111' for g in grades.values()), len(grades))
        if args.out:
            dump(args.out, run)
    else:
        for j, p in packets()[0].items():
            folder = args.folder / j
            folder.mkdir(parents=True, exist_ok=True)
            (folder/'RUBRIC.md').write_text(RUBRIC)
            dump(folder/'items.json', p)
            print(folder, len(p['items']))


if __name__ == '__main__':
    main()
