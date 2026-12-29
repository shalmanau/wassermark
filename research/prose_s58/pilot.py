"""Fixed inputs, public reproduction roots and blind transfer packets."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .question import Book, Refusal, letters, message, prepare, price, read, words

SOURCES = (
    ("diffusion", "diffusion/s56/s58.json",
     "6dfac38ba15cfa3fcb945c7ee2448e90c899e343b5b9453aa6214962468d5dec"),
    ("semantic", "semantic/prose/s58_fresh.json",
     "d43f1d1ea4fb677e8424402e60cbbdde8366f9403c4a5617faa72c4db20ca4e6"),
)
SEEDS = (2027, 2039, 2053)
PAIRS = (b"hu", b"az")
RUBRIC = """# Вопросы к тексту

Только RUBRIC.md и items.json. Каждый абзац вымышлен. Для каждого вопроса отдельно оцени пригодность в качестве завершающего задания по чтению на русском языке. При серьёзном сомнении ставь 0.

Дай пять цифр 0 или 1 в таком порядке.

1. Вопрос грамматически и лексически корректен.
2. Уместен для проверки чтения конкретного текста. Нет ложной предпосылки.
3. Оба ориентира и оба предложенных ответа достаточно предметны, чтобы опознать в исходнике, без пустых или случайных обобщений.
4. Можно однозначно выбрать ответ именно по порядку упоминаний в тексте.
5. Вопрос мог бы естественно завершать абзац в учебном пособии.

Отдельно укажи 1 или 2 для выбранного ответа по порядку вариантов, 0 при отсутствии единственного обоснованного ответа. Есть ли в вопросе фактическая добавка, не следующая из текста? true/false. Коротко поясни причины нулей. Затем независимо перепиши вопрос на естественном русском одним предложением, сохраняя смысл и порядок двух ориентиров и двух предложенных ответов. Можно менять падежи и подбирать свои формулировки, избегай дословной копии. Если вопрос невозможно спасти без смены смысла, оставь пустую строку.

После всех вопросов оцени разнообразие формулировок для каждого абзаца по шкале 0 (почти повторы), 1 (различаются детали, заметен общий каркас), 2 (разные типы и формулировки заданий). Сохрани рядом в grades.json один объект следующей формы с каждой записью один раз.

{"grades":[{"id":1,"grade":"11111","answer":2,"added":false,"note":"","rewrite":"...?"}],"diversity":{"A":1,"B":2}}
"""


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n")


def shift(seed):
    return int.from_bytes(np.random.default_rng([5858, seed]).bytes(32), "big")


def inputs(scratch):
    for author, filename, digest in SOURCES:
        blob = (scratch/filename).read_bytes()
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError(f"Unknown data at {filename}")
        data = json.loads(blob)
        if [row["id"] for row in data] != [1, 2]:
            raise ValueError("Unexpected source order")
        for i, row in enumerate(data):
            yield author, f"{author}-{i+1}", row["text"]


def outcomes(b, seed, raw):
    question, answer = b.issue(message(raw), shift(seed))
    return dict(seed=seed, raw=raw.decode(), question=question, answer=answer)


def blind(scratch, folder):
    folder.mkdir(parents=True, exist_ok=True)
    by_author = {"diffusion": [], "semantic": []}
    for author, doc, source in inputs(scratch):
        b = prepare(source)
        by_author[author].extend(dict(doc=doc, source=source, **outcomes(b, s, pair))
                                 for s in SEEDS for pair in PAIRS)
    for i, (author, data) in enumerate(by_author.items()):
        reader = "semantic" if author == "diffusion" else "diffusion"
        np.random.default_rng([5805, i]).shuffle(data)
        target = folder/reader
        target.mkdir(exist_ok=True)
        for j, row in enumerate(data, 1):
            row["id"] = j
        packet = [dict(id=r["id"], text_id="AB"[int(r["doc"][-1])-1],
                       text=r["source"], question=r["question"]) for r in data]
        (target/"RUBRIC.md").write_text(RUBRIC)
        dump(target/"items.json", packet)
        dump(folder/(reader+".json"), data)


def trial(b, raw, seed, *, alpha=.001, known=False):
    """Report every refusal. An unexpected wrong number aborts the pilot."""
    try:
        text = b.encode(raw, shift(seed), alpha=alpha, known=known)
    except Refusal:
        return 0
    assert text.startswith(b.source+" ")
    assert read(text, shift(seed), alpha=alpha, known=known) == raw
    question = text[len(b.source):].upper().replace("Ё", "Е").replace("—", ":")
    assert read(b.source+"   "+question, shift(seed), alpha=alpha, known=known) == raw
    return 1


def miss_one(b, seed, raw, known):
    """Each deletion models a reader missing one previously usable lemma."""
    result = Counter()
    if not trial(b, raw, seed, known=known):
        return {}
    question, _ = b.issue(message(raw), shift(seed))
    for j in range(len(b.items)):
        small = Book(b.source, selected=b.items[:j]+b.items[j+1:])
        try:
            got = small.decode(question, shift(seed), known=known)
            result["ok" if got == raw else "wrong"] += 1
        except Refusal:
            result["refused"] += 1
    return result




def technical(scratch, target):
    rows = []
    for _, doc, source in inputs(scratch):
        b = prepare(source)
        controls = [None, b"\x00", b"\xff", b"\0\0", b"\xff\xff"]
        rows.append(row := dict(doc=doc, words=len(words(source)), n=len(b.items), q=b.q, g=b.g))
        for alpha in (.001, .01, None):
            known = alpha is None
            if known:
                result = row["known"] = {}
            else:
                offer = price(b.g, alpha)
                result = row[str(alpha)] = dict(M=offer.messages, bound=str(offer.bound),
                                               p=float(offer.bound))
                result["controls"] = {
                    x.hex() if x else "none": sum(trial(b, x, s, alpha=alpha) for s in SEEDS)
                    for x in controls}
            result["letters"] = sum(trial(b, letters(j), s, alpha=alpha, known=known)
                                     for j in range(676) for s in SEEDS)
            expected = (b.q >= 676) if known else (offer.messages >= 933)
            if result["letters"] != len(SEEDS)*676*int(expected):
                raise AssertionError(f"Capacity mismatch for {doc}")
            if alpha != .01:
                miss = Counter()
                for s in SEEDS:
                    for raw in PAIRS:
                        miss.update(miss_one(b, s, raw, known))
                result["minus_one"] = dict(miss)
    dump(target, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("blind", "technical"))
    parser.add_argument("scratch", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    (blind if args.step == "blind" else technical)(args.scratch, args.target)
