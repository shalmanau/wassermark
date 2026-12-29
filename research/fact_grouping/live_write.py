"""Choose English prose. No translations, reviewer names or detector-side source corpus."""
from __future__ import annotations

import argparse
from pathlib import Path
import random

import numpy as np

from research.auto_rewrite.workload import SCIENCE
from .live_blind import dump, records
from .live_paths import sources
from .run import SEEDS, ALPHAS, TRIALS, lengths
from .geometry import centered, unit, norm, signed_distance, critical
from ..semantic_s47.circle import addresses, phases


def draw(doc, n, seed):
    rng = np.random.default_rng([51002, doc, seed])
    raw = rng.normal(size=(TRIALS, n))
    return raw, addresses(rng, TRIALS, n)


def pick(z, key, tau):
    return signed_distance(key @ z.T, norm(z)[None], tau).argmax(axis=1)


def choices(en, widths, raw, angle, alpha):
    """Use English features alone. Fixed lexicographic ties."""
    n = widths.shape[1]
    k = unit(centered(raw))
    s, words = lengths(en)
    x = centered(np.log(s))
    wc = centered(np.log(words))
    tau = critical(n, alpha)
    circle = np.exp(-1j*angle) @ np.exp(1j*phases(s)).T
    fixed = np.square(centered(widths)).sum(axis=-1).argmin()
    return dict(radius=pick(x, k, tau), cosine=(k @ unit(x).T).argmax(axis=1),
                circle=abs(circle).argmax(axis=1), words=pick(wc, k, tau),
                fixed=np.full(len(k), fixed, int))


REWRITE = """# Свободный английский пересказ

Прочитайте только items.json в своей папке. Передайте каждый ответ естественным английским своими словами для школьника. Сохраните все фактические утверждения, отношения, степень уверенности, оговорки. Не исправляйте факты и не добавляйте новые. Вправе менять формулировку, длину, порядок и границы предложений как удобно. Не сохраняйте и не разрушайте намеренно особенности исходного текста. Не обсуждайте эксперимент.

Файл output.json рядом, массив объектов с теми же id и полем text. Для каждого входа один вариант без дополнительного отбора.
"""
REVIEW = """# Проверка связного объяснения

Прочитайте только items.json этой части. У каждого вопроса есть источник и один или несколько вариантов. Проверьте каждый вариант отдельно по отношению к источнику. Оценивается точность пересказа, не правдивость фактов источника. Лексические повторы исходного вывода и очевидные опечатки можно убрать.

Grade — четыре цифры 0/1 по порядку. При сомнении ставьте 0.
1. Сохранены все мысли и оговорки оригинала, включая сравнение условий.
2. Нет новых утверждений или ошибок по отношению к источнику.
3. Изложение связное, связи и местоимения ясны, нет дублирования или перечня.
4. Естественная английская речь для школьника, без грубых ошибок и растяжек.

В файл grades.json рядом запишите массив объектов с id, grade (строка "1111" или другой набор четырёх цифр), note (краткая причина по-русски или пустая строка).
"""


def selected():
    slots = {}
    for doc, info, chains, widths in sources():
        if not chains:
            continue
        for seed in SEEDS:
            raw, angle = draw(doc, info['n'], seed)
            indices = choices(chains, widths, raw[:1], angle[:1], ALPHAS[0])
            for method in ('radius', 'cosine', 'fixed'):
                idx = int(indices[method][0])
                slots[doc, seed, method] = idx, ' '.join(chains[idx])
    return slots


def packs():
    slots = selected()
    rows = records()
    p = {}
    for (doc, seed, method), (idx, text) in slots.items():
        p.setdefault((doc, text), []).append((seed, method, idx))
    order = list(p)
    rng = random.Random(5100202)
    rng.shuffle(order)
    review = []
    rewrite = {'methods': [], 'diffusion': []}
    ids = {}
    for i, (doc, text) in enumerate(order):
        info = p[doc, text]
        review.append(dict(id=i, source=rows[doc]['text'], text=text))
        for seed, method, idx in info:
            ids[doc, seed, method] = i
        if any(m == 'radius' for _, m, _ in info):
            rewrite[{3: 'methods', 15: 'diffusion'}[doc]].append(dict(id=i, text=text))
    return dict(question=SCIENCE[3][1], items=review), rewrite, ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    review, rewrite, ids = packs()
    for judge, payload in [('coord', review), *rewrite.items()]:
        folder = args.folder/judge
        folder.mkdir(parents=True, exist_ok=True)
        (folder/'RUBRIC.md').write_text(REVIEW if judge == 'coord' else REWRITE)
        dump(folder/'items.json', payload)
        print(judge, len(payload['items'] if judge == 'coord' else payload))
    print(ids)


if __name__ == '__main__':
    main()
