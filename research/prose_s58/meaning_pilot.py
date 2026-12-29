"""S58c. Frozen blind trial of two-quotation exercises, with strict refusals."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import meaning as m
from .pilot import SEEDS, PAIRS, dump

FILES = (
    ("diffusion", "diffusion/s56/s58c.json",
     "7fd4f223d93402ea7214fca74ed0ede3042492d3cda30c9c38f75e4fa72a762f"),
    ("semantic", "semantic/prose/s58c_fresh.json",
     "0fea1b83aa0d81dbc06b3aedda6e751cc015e18d0f7f502855bfff09e48ecd52"),
)
RUBRIC = """# Вопросы о смысле фрагментов

Открой только RUBRIC.md и items.json. Два вымышленных абзаца. Оцени каждое задание отдельно как заключительный вопрос к учебному тексту. Цель читателя — на основании самого абзаца ответить на обе части вопроса. Вариантов верного пересказа, объяснения или заголовка может быть несколько.

Запиши пять цифр 0 или 1 в таком порядке. При существенном сомнении ставь 0 и коротко поясни.

1. Грамматически и лексически корректен.
2. Уместен как содержательная проверка чтения именно этого текста. Обе задачи осмысленны, нет ложной предпосылки.
3. Обе цитаты представляют содержательные, цельные и значимые для рассказа отрывки.
4. На обе части можно дать обоснованный ответ по самому абзацу, без догадки о том, чего там нет.
5. Такой вопрос естественно завершает абзац в учебном пособии.

Отдельно отметь, появились ли в вопросе новые факты (added true/false). Дай короткий ответ на каждую часть. Самостоятельно перефразируй вопрос одним предложением, сохранив смысл, сами цитаты дословно и в исходном порядке. Если это невозможно, оставь пустую строку. Пустое задание получает все нули и пустые ответы.

После всех вопросов оцени разнообразие формулировок для каждого абзаца по шкале 0 (почти повторы), 1 (различаются детали, заметен общий каркас), 2 (разные типы и формулировки заданий). Сохрани рядом в grades.json один объект следующей формы с каждой записью один раз.

{"grades":[{"id":1,"grade":"11111","answer":["кратко","кратко"],"added":false,"note":"","rewrite":"...?"}],"diversity":{"A":1,"B":2}}
"""


def shift(s):
    return int.from_bytes(np.random.default_rng([5861, s]).bytes(32), "big")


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
        for s in SEEDS:
            for pair in PAIRS:
                try:
                    final = m.Writer(source).encode(pair, shift(s))
                    query = final[len(source)+1:]
                except m.Refusal:
                    query = ""
                by_author[author].append(dict(doc=doc, seed=s, raw=pair.decode(),
                                              source=source, question=query))
    for j, (author, data) in enumerate(by_author.items()):
        reader = "semantic" if author == "diffusion" else "diffusion"
        np.random.default_rng([5861, j]).shuffle(data)
        target = work/reader
        target.mkdir(exist_ok=True)
        for i, r in enumerate(data, 1):
            r["id"] = i
        packet = [dict(id=r["id"], text_id="AB"[int(r["doc"][-1])-1],
                       text=r["source"], question=r["question"]) for r in data]
        (target/"RUBRIC.md").write_text(RUBRIC)
        dump(target/"items.json", packet)
        dump(work/(reader+".json"), data)


def test_edits(text, raw, s, alpha):
    hits = Counter()
    matches = tuple(m.TOKEN.finditer(text))
    assert m.read(text.upper().replace("«", "").replace("»", "")
                  .replace("Ё", "Е"), s, alpha=alpha) == raw
    for i, match in enumerate(matches):
        nearby = matches[(i+1) % len(matches)].group()
        if m.words(nearby) == m.words(match.group()):
            nearby = next(x.group() for x in matches if m.words(x.group()) != m.words(match.group()))
        for label, token in (("near", nearby), ("new", "светофильтр")):
            edited = text[:match.start()] + token + text[match.end():]
            assert m.read(edited, s, alpha=alpha) == raw
            hits[label] += 1
    return hits


def one_level(source, alpha):
    _, data = m.split_source(source)
    cap = m.space(tuple(map(len, data)), alpha)
    row = dict(n=cap.n, words=sum(map(len, data)), g=cap.g, k=cap.k,
               bound=str(cap.price), price=float(cap.price), pilots=[])
    if not cap.k:
        row["refused"] = "insufficient"
        return row
    writer = m.Writer(source, alpha)
    try:
        m.parse(source, alpha=alpha)
    except m.Refusal:
        pass
    else:
        raise AssertionError("Unexpected question in source")
    base = None
    for seed in SEEDS:
        s = shift(seed)
        sent, edits, lengths = [], Counter(), []
        for raw in PAIRS:
            try:
                text = writer.encode(raw, s)
            except m.Refusal:
                continue
            edits.update(test_edits(text, raw, s, alpha))
            base = base or text
            sent.append(raw.decode())
            lengths.append(len(m.words(text[len(source)+1:])))
        cases = dict(presence=range(-257, -256), byte=range(-256, 0), letters=range(676))
        available = Counter()
        for label, choices in cases.items():
            for idx in choices:
                raw = m.payload(idx)
                try:
                    final = writer.encode(raw, s)
                except m.Refusal:
                    continue
                assert m.read(final, s, alpha=alpha) == raw
                available[label] += 1
        row["pilots"].append(dict(seed=seed, sent=sent, edits=edits, available=available,
                                  question_words=lengths))
    if base:
        _, r = m.parse(base, alpha=alpha)
        trials, hits = 65536, 0
        rng = np.random.default_rng([5861, 6000, int(1000*alpha), len(source)])
        for _ in range(trials):
            try:
                cap.detect(r, int.from_bytes(rng.bytes(32), "big"))
            except m.Refusal:
                continue
            hits += 1
        row["negative"] = dict(trials=trials, hits=hits)
    return row


def technical(root, out):
    results = []
    for _, doc, source in inputs(root):
        for alpha in (.001, .01):
            row = dict(doc=doc, alpha=alpha, **one_level(source, alpha))
            results.append(row)
            print(doc, row["n"], alpha, row["k"], flush=True)
    dump(out, results)


def audit(root, out):
    rows = []
    with TemporaryDirectory() as work:
        blind(root, Path(work))
        for reader in ("diffusion", "semantic"):
            packet = json.loads((Path(work)/(reader+".json")).read_text())
            graded = json.loads((root/"blind"/reader/"grades.json").read_text())
            lookup = {r["id"]: r for r in graded["grades"]}
            assert len(packet) == len(lookup) == len(graded["grades"])
            for p in packet:
                a = lookup[p["id"]]
                score = a["grade"]
                assert len(score) == 5 and not set(score)-set("01")
                assert isinstance(a["added"], bool)
                assert len(a["answer"]) == 2
                good = bool(p["question"]) and score.startswith("1111") and all(a["answer"]) and not a["added"]
                outcome = "unavailable"
                if p["question"]:
                    try:
                        got = m.read(p["source"] + " " + a["rewrite"], shift(p["seed"]))
                    except m.Refusal:
                        outcome = "refused"
                    else:
                        outcome = "correct" if got == p["raw"].encode() else "wrong"
                div = graded["diversity"]["AB"[int(p["doc"][-1])-1]]
                rows.append(dict(doc=p["doc"], reviewer=reader, seed=p["seed"],
                                 raw=p["raw"], id=p["id"], question=p["question"],
                                 score=score, accepted=good, added=a["added"], diversity=div,
                                 transfer=outcome))
    counts = {}
    for doc in sorted({r["doc"] for r in rows}) + ["all"]:
        subset = [r for r in rows if r["doc"] == doc or doc == "all"]
        counts[doc] = dict(n=len(subset), distinct=len(set(r["question"] for r in subset if r["question"])),
                           scores=[sum(int(r["score"][j]) for r in subset) for j in range(5)],
                           added=sum(r["added"] for r in subset),
                           accepted=sum(r["accepted"] for r in subset),
                           transfer=Counter(r["transfer"] for r in subset),
                           diversity=min(r["diversity"] for r in subset))
    dump(out, dict(counts=counts, rows=rows))
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("blind", "technical", "audit"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    {"blind": blind, "technical": technical, "audit": audit}[args.step](args.input, args.output)
