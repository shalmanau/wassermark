"""Generate blind S72-D controls on the six already published assignments."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from time import perf_counter

from . import clauses as c

HERE = Path(__file__).parent
JUDGES = ("methods", "semantic", "coordinator")
RUBRIC = """# Связность короткого ответа

Откройте только RULES.md и items.json. Оцените без поиска каждую из 12
строк на английском по вопросу, двум обязательным и шести разрешённым
фактам. Оценивайте абзацы по отдельности, даже если узнаёте ранее
встречавшуюся тему. Не угадывайте какой способ применялся. Нужен файл
grades.json рядом в исходном порядке с массивом из объектов вида

    {"id": 1, "grade": "1111", "missing": [], "context": [], "flow": 2, "note": ""}

grade — четыре двоичные цифры в следующем порядке.

1. Обе важные мысли переданы, кто такая героиня и её роль в полётах.
2. Нет искажения или нового утверждения сверх сведений. Проверяйте,
   в частности, не добавилась ли связь между фактами, изменившая дату,
   исполнителя или смысл. Не проверяйте достоверность самой справки.
3. Английский связный и естественный для одного абзаца, без списка.
4. Нет навязчивых повторов, обрыва или незавершённой мысли.

missing — номера исчезнувших дополнительных сведений по порядку details
с единицы. context — номера деталей, вырванных из контекста настолько,
что смысл неясен или читателю придётся самостоятельно додумывать, к кому
или о чём утверждение. Для недостатка опоры в обязательном ядре ставьте
0 в context. Удалённое по времени событие само по себе не ошибка.
Полнота и контекст отмечаются отдельно и не требуют автоматических нулей.
flow — 0 для невразумительной прозы или голого перечня без связей, 1
для понятного абзаца с заметными швами, резкими скачками, монотонными
началами, 2 для плавного связного ответа без нужды в заметной редактуре.
Оценка 1 совместима с четвёркой единиц. В note дайте краткую причину
по-русски при нуле, пропуске, недостатке контекста или flow ниже 2.
"""


def json_read(path):
    return json.loads(Path(path).read_bytes())


def json_save(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def jobs():
    # Keep imports of the model-facing runner away from the planner.
    from research.evidence_s72.write import assignments
    return list(assignments())


def inputs(job):
    return tuple(c.DATA["core"] + [c.DATA["extra"][k] for k in job["plan"]])


def realize(facts, mode, tok):
    if mode in ("B0", "B1"):
        return c.ordinary(facts, mode == "B0")
    if mode != "B2":
        raise ValueError(mode)
    slots = c.make(facts, tok)
    return c.emit(slots, c.select(slots))


def describe(facts, mode, text, tok):
    slots = c.make(facts, tok)
    if mode in ("B0", "B1"):
        restored = tuple(re.split(r"(?<=\.) ", text))
    else:
        restored = c.recover(text, slots)
    expected = tuple(c.SOURCE[i] for i in c.order(facts, mode == "B0"))
    if restored != expected:
        raise ValueError("Inverse failed")
    starts = [s.split()[0].casefold() for s in re.split(r"(?<=\.) ", text)]
    return dict(text=text, recovered=len(restored), words=c.wc(text), bpe=len(c.encode(tok, text)),
                sentences=len(starts), repeated=sum(x == y for x, y in zip(starts, starts[1:])),
                joins=8-len(starts), choices=sum(len(s.choices) > 1 for s in slots),
                eligible_joins=sum(any(k.startswith(",") for k in s.choices) for s in slots),
                fixed_width_failures=sum(s.locked for s in slots))


def build(tok):
    rows = {}
    tasks = jobs()
    if [job["id"] for job in tasks] != [1,2,3,4,5,6]:
        raise ValueError("Unexpected assignments")
    for job in tasks:
        facts = inputs(job)
        for arm in ("B0", "B1", "B2"):
            t = perf_counter()
            text = realize(facts, arm, tok)
            elapsed = perf_counter() - t
            rows[arm + "-" + str(job["id"])] = dict(
                id=job["id"], arm=arm, plan=job["plan"], seconds=elapsed,
                **describe(facts, arm, text, tok))
    return rows


def packets(rows, judge, arms=("B0", "B2")):
    tags = sorted(k for k, r in rows.items() if r["arm"] in arms)
    rng = Random(727240 + JUDGES.index(judge) + 10 * int("B3" in arms))
    rng.shuffle(tags)
    return {k:dict(id=i, question=c.DATA["question"], core=c.DATA["core"],
                   details=[c.DATA["extra"][t] for t in rows[k]["plan"]],
                   text=rows[k]["text"]) for i,k in enumerate(tags, 1)}


def write_packets(rows, base, arms=("B0", "B2")):
    for judge in JUDGES:
        dst = base / judge
        dst.mkdir(parents=True, exist_ok=True)
        if (dst / "grades.json").exists():
            raise ValueError("Already reviewed")
        (dst / "RULES.md").write_text(RUBRIC)
        json_save(dst / "items.json", list(packets(rows, judge, arms).values()))


def grades(rows, base, arms=("B0", "B2")):
    out = {}
    for judge in JUDGES:
        dst = base / judge
        pack = packets(rows, judge, arms)
        if (json_read(dst / "items.json") != list(pack.values())
                or (dst / "RULES.md").read_text() != RUBRIC):
            raise ValueError("Modified packet")
        path = dst / "grades.json"
        info = {}
        for tag, g in zip(pack, json_read(path), strict=True):
            if (g["id"] != pack[tag]["id"] or not re.fullmatch("[01]{4}", g["grade"])
                    or type(g["flow"]) is not int or g["flow"] not in (0, 1, 2)):
                raise ValueError((judge, tag, "bad grade"))
            for k, min_value in (("missing", 1), ("context", 0)):
                a = g[k]
                if (not isinstance(a,list) or len(a) != len(set(a))
                        or any(type(i) is not int or not min_value <= i <= 6 for i in a)):
                    raise ValueError((judge, tag, "invalid reference"))
            if not g["note"].strip() and (g["grade"]!="1111" or g["context"]
                                          or g["missing"] or g["flow"]<2):
                raise ValueError((judge, tag, "missing reason"))
            info[tag] = g
        out[judge] = dict(sha256=sha256(path.read_bytes()).hexdigest(), ratings=info)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tokenizer", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    tok = c.tokenizer(args.tokenizer)
    results = build(tok)
    write_packets(results, args.folder / "blind")
    json_save(args.folder / "controls.json", results)
    print("prepared", len(results), "controls")
