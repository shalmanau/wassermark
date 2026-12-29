"""S81 predeclared subsampling, randomized views and quality counts."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import random

from research.rewrite_s78.source import docs, read, public_info, save

HERE = Path(__file__).parent
RULES = """# Независимая оценка правок S81

До сдачи читай только этот файл и packet.json. Не пытайся угадывать алгоритм.
Каждый номер относится к одной паре исходное предложение / изменённое предложение.
Изменённые слова разных номеров НЕ накапливаются.
Для разбора связей и повторов перед заданиями приведён контекст.
Прими исходные факты за данные, не проверяй их по внешним источникам.

Три знака 0 или 1 для каждой пары в следующем порядке.

1. Полностью сохранён смысл, включая участников, роли, время, отрицание, конкретность,
   степень уверенности, отношение автора и все ограничения. Иная правдоподобная деталь
   не засчитывается.
2. Изменение не создаёт ошибки в грамматике, согласовании или управлении.
3. Замена уместна в сочетании с остальными словами и в данном контексте звучит
   как обычная естественная русская речь.

Не штрафуй за дефекты исходника, если подстановка их не усугубила.
В случае сомнения ставь 0 по спорному критерию. Для каждого нуля нужна
краткая причина по-русски. Не цитируй слова, имена и сведения из текстов.
Не копируй исходники в репозиторий. Сохрани рядом в ratings.txt строго по строке
на каждый номер, номер затем три цифры и пояснение для всех неполных оценок.

Пример строки для одобренной правки

1 111
"""


def selected(corpora, run):
    manifest = read(run / "screen.json")
    if manifest["n"] != 8 or manifest["stop"] != "review":
        raise ValueError("Screen failed or incomplete")
    rng = random.Random(81051)
    for doc, stats in zip(docs(corpora), manifest["cases"], strict=True):
        info = public_info(doc)
        result = read(run / (doc["doc"] + ".json"))
        if result["info"] != stats or not all(stats[k] == v for k,v in info.items()):
            raise ValueError("Changed source")
        top = {a: [] for a in "BHR"}
        for k, (src, row) in enumerate(zip(doc["sentences"], result["sentences"], strict=True)):
            if src != row["src"]:
                raise ValueError("Source mismatch")
            for site in row["sites"]:
                for arm, i in site["best"].items():
                    if i is None:
                        continue
                    alt = site["variants"][i]
                    if src[:site["start"]] + alt["new"] + src[site["stop"]:] != alt["alt"]:
                        raise ValueError("Wrong single substitution")
                    key = f'{doc["doc"]}:{k}:{site["start"]}:{i}'
                    top[arm].append((key, src, alt["alt"]))
        questions = {}
        for arm, choices in top.items():
            if len(choices) != stats["counts"].get(arm, 0):
                raise ValueError("Alternative count mismatch")
            for key, src, alt in rng.sample(choices, min(5, len(choices))):
                obj = questions.setdefault(key, dict(key=key, src=src, alt=alt, arms=[]))
                obj["arms"].append(arm)
        yield doc, stats, questions


def draw(data, reviewer):
    docs = list(data)
    rng = random.Random(f"81051-panel-{reviewer}")
    rng.shuffle(docs)
    packet, links = [], []
    for doc, stats, questions in docs:
        view = list(questions.values())
        rng.shuffle(view)
        rows = []
        for obj in view:
            links.append(obj["key"])
            rows.append(dict(id=len(links), src=obj["src"], alt=obj["alt"]))
        if rows:
            packet.append(dict(context=" ".join(doc["sentences"]), items=rows))
    if len(links) != len(set(links)):
        raise ValueError("Duplicate alternative")
    return packet, links


def grades(links, raw):
    marks = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        num, grade, *why = line.split(maxsplit=2)
        i = int(num)
        if not 1 <= i <= len(links) or links[i-1] in marks or set(grade)-set("01") or len(grade)!=3:
            raise ValueError("Invalid mark " + num)
        if "0" in grade and not why:
            raise ValueError("Need reasons for rejection")
        marks[links[i-1]] = grade
    if len(marks) != len(links):
        raise ValueError("Incomplete panel")
    return marks


def review(corpora, run, packets, join):
    if packets.resolve().is_relative_to(HERE.parents[1]):
        raise ValueError("Store packets outside repository")
    data = list(selected(corpora, run))
    contrasts = {}
    audits = []
    for i in (1, 2):
        packet, links = draw(data, i)
        folder = packets / str(i)
        if not join:
            save(folder / "packet.json", packet)
            (folder / "RULES.md").write_text(RULES)
            print("packet", i, len(links))
            continue
        if read(folder / "packet.json") != packet or (folder / "RULES.md").read_text() != RULES:
            raise ValueError("Changed review packet")
        raw = (folder / "ratings.txt").read_text()
        audits.append(dict(digest=hashlib.sha256(raw.encode()).hexdigest(), marks=grades(links, raw)))
    if not join:
        return
    total_words = sum(x["whitespace_words"] for _, x, _ in data)
    sample = {}
    for doc, info, questions in data:
        for key, q in questions.items():
            codes = [a["marks"][key] for a in audits]
            both = "".join(x if x == y else "0" for x, y in zip(*codes, strict=True))
            sample[key] = dict(arms=q["arms"], marks=codes, both=both)
    for a in "BHR":
        by_doc = {}
        for doc, info, questions in data:
            active = [sample[k] for k, q in questions.items() if a in q["arms"]]
            kept = info["counts"].get(a,0)
            n = len(active)
            good = sum(r["both"] == "111" for r in active)
            by_doc[doc["doc"]] = dict(n=n, kept=kept, good=good,
                                       estimated=good*kept/n if n else 0)
        obs = [q for q in sample.values() if a in q["arms"]]
        n = len(obs)
        valid = sum(q["both"] == "111" for q in obs)
        estimate = sum(r["estimated"] for r in by_doc.values())
        rate = 100 * estimate / total_words
        contrasts[a] = dict(by_doc=by_doc, n=n, good=valid, estimated=estimate,
                            meaning=sum(q["both"][0] == "1" for q in obs),
                            grammar=sum(q["both"][1] == "1" for q in obs),
                            natural=sum(q["both"][2] == "1" for q in obs),
                            precision=valid/n if n else None, rate=rate,
                            sufficient=n >= 25 and valid >= .85*n and rate >= 5)
    passed = contrasts["R"]["sufficient"] and contrasts["R"]["estimated"] >= .75 * max(
        d["estimated"] for d in contrasts.values())
    result = dict(words=total_words, n=len(sample), hashes=[a["digest"] for a in audits],
                  agree=sum((q["marks"][0]=="111") == (q["marks"][1]=="111")
                            for q in sample.values()),
                  passed=passed, comparisons=contrasts, cases=sample)
    save(run / "quality.json", result)
    print(total_words, len(sample), passed)
    for a, record in contrasts.items():
        print(a, {k:v for k,v in record.items() if k != "by_doc"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("corpora", "run", "packets"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--join", action="store_true")
    review(**vars(cli.parse_args()))
