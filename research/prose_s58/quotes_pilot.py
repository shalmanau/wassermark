"""Frozen S58b quotation benchmark. The input text is never rewritten."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import quotes as q
from .pilot import SEEDS, PAIRS, dump
from .score import review

FILES = (
    ("diffusion", "diffusion/s56/s58b.json",
     "962dfb329ddd5a2086cd1b652d03b9218167d87268696424cbe7158c0cef4971"),
    ("semantic", "semantic/prose/s58b_fresh.json",
     "0df4c96eb41df09bacd03200ba1c0393c4d22f99255d3e4eaab45097b0d63c50"),
)
RUBRIC = """# Вопросы о порядке фрагментов

Открой только RUBRIC.md и items.json, оцени каждый вариант отдельно. Абзацы вымышлены. Читатель должен найти, что в тексте написано между двумя фрагментами, и выбрать один из двух вариантов. Отрывки могут быть частями предложений. При существенном сомнении ставь 0.

Дай пять цифр 0 или 1 в таком порядке.

1. Вопрос грамматически и лексически корректен.
2. Уместен как задание по чтению данного текста. Нет ложной предпосылки.
3. Все четыре цитаты содержательны как ориентиры или варианты для выбора, без пустых или случайных сочетаний слов.
4. По порядку фрагментов можно однозначно выбрать ответ.
5. Вопрос естественно завершает абзац в учебном пособии.

Отдельно укажи 1 или 2 для выбранного ответа по порядку вариантов, 0 при отсутствии единственного обоснованного ответа. Есть ли в вопросе фактическая добавка, не следующая из текста? true/false. Коротко поясни причины нулей. Затем независимо перепиши вопрос на естественном русском одним предложением, изменив формулировку, но сохранив сами цитаты дословно и в исходном порядке. Если вопрос нельзя восстановить, оставь пустую строку. Пустое задание получает все нули.

После всех вопросов оцени разнообразие формулировок для каждого абзаца по шкале 0 (почти повторы), 1 (различаются детали, заметен общий каркас), 2 (разные типы и формулировки заданий). Сохрани рядом в grades.json один объект следующей формы с каждой записью один раз.

{"grades":[{"id":1,"grade":"11111","answer":2,"added":false,"note":"","rewrite":"...?"}],"diversity":{"A":1,"B":2}}
"""


def shift(s):
    return int.from_bytes(np.random.default_rng([5859, s]).bytes(32), "big")


def inputs(root):
    for author, filename, digest in FILES:
        content = (root/filename).read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Unknown source {filename}")
        pair = json.loads(content)
        if len(pair) != 2:
            raise ValueError("Expected a pair")
        for i, row in enumerate(pair, 1):
            yield author, f"{author}-{i}", row["text"]


def blind(root, work):
    work.mkdir(parents=True, exist_ok=True)
    by_author = {"diffusion": [], "semantic": []}
    for author, doc, source in inputs(root):
        w = q.Writer(source)
        for s in SEEDS:
            for pair in PAIRS:
                try:
                    query, answer = w.issue(q.message(pair), shift(s))
                except q.Refusal:
                    query, answer = "", 0
                by_author[author].append(dict(doc=doc, seed=s, raw=pair.decode(),
                                              source=source, question=query, answer=answer))
    for j, (author, data) in enumerate(by_author.items()):
        reader = "semantic" if author == "diffusion" else "diffusion"
        np.random.default_rng([5859, j]).shuffle(data)
        target = work/reader
        target.mkdir(exist_ok=True)
        for i, r in enumerate(data, 1):
            r["id"] = i
        packet = [dict(id=r["id"], text_id="AB"[int(r["doc"][-1])-1],
                       text=r["source"], question=r["question"]) for r in data]
        (target/"RUBRIC.md").write_text(RUBRIC)
        dump(target/"items.json", packet)
        dump(work/(reader+".json"), data)


def test_edits(text, raw, s):
    hits = Counter()
    matches = tuple(q.TOKEN.finditer(text))
    assert q.read(text.upper().replace("—", "").replace("«", "").replace("»", "")
                  .replace("Ё", "Е"), s) == raw
    for i, match in enumerate(matches):
        nearby = matches[(i+1) % len(matches)].group()
        if nearby == match.group():
            nearby = next(m.group() for m in matches if m.group() != match.group())
        for label, token in (("near", nearby), ("new", "светофильтр")):
            edited = text[:match.start()] + token + text[match.end():]
            assert q.read(edited, s) == raw
            hits[label] += 1
    return hits


def count(w, s, choices):
    passed = []
    first = 0
    for m in choices:
        u = next(w.candidates(m, s), None)
        if u is not None:
            passed.append(m)
            first += int(-u[2] == w.cap.labels(m).start)
    return dict(n=len(choices), first=first, available=len(passed))


def technical(root, out):
    results = []
    for _, doc, source in inputs(root):
        w = q.Writer(source)
        cap = w.cap
        try:
            q.parse(source)
        except q.Refusal:
            pass
        else:
            raise AssertionError("Unexpected question in source")
        row = dict(doc=doc, n=cap.n, windows=len(w.scores), q=cap.q, g=cap.g, k=cap.low,
                   j=cap.full, bound=str(cap.bound), price=float(cap.bound), pilots=[])
        results.append(row)
        base = None
        for seed in SEEDS:
            s = shift(seed)
            sent, edits = 0, Counter()
            for raw in PAIRS:
                try:
                    text = w.encode(raw, s)
                except q.Refusal:
                    continue
                assert q.read(text, s, known=True) == raw
                edits.update(test_edits(text, raw, s))
                base = base or text
                sent += 1
            cases = dict(presence=range(-257, -256), byte=range(-256, 0),
                         letters=range(676), other=range(676, 65536))
            row["pilots"].append(dict(seed=seed, sent=sent, edits=edits,
                                      **{label: count(w, s, choices) for label, choices in cases.items()}))
        if base:
            _, r = q.parse(base)
            trials, hits = 65536, 0
            rng = np.random.default_rng([5859, 6000, len(results)])
            for _ in range(trials):
                u = (r - int.from_bytes(rng.bytes(32), "big")) % cap.g
                try:
                    cap.index(u)
                    hits += 1
                except q.Refusal:
                    pass
            row["negative"] = dict(trials=trials, hits=hits)
        print(doc, row["n"], row["k"], row["j"], flush=True)
    dump(out, results)


def audit(root, out):
    with TemporaryDirectory() as work:
        blind(root, Path(work))
        data = review(root, Path(work), q, shift)
        data["counts"].pop("primary")
        dump(out, data)
        print(json.dumps(data["counts"], ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("blind", "technical", "audit"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    {"blind": blind, "technical": technical, "audit": audit}[a.step](a.input, a.output)
