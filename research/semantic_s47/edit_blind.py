"""Generate the masked review packet for S47-B2. No access to signal or key."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re

HERE = Path(__file__).resolve().parent
RUBRIC = """Для каждой пары A и B сравните обе версии с соседями before и after, порядок версий случайный.
Выставьте три независимые двоичные оценки.
1. Равноценность. У A и B те же фактические утверждения, отношения, участники, условия и степень уверенности.
2. Язык. Обе версии грамматичны и достаточно естественны на английском.
3. Окружение. Каждую версию можно поставить между данными соседями без нового разрыва связности или смены референта.
Если сомневаетесь, ставьте 0. Оценивайте именно изменения между версиями. Уже существующее научное заблуждение в обеих версиях не означает потерю равноценности. Отметьте такие случаи отдельно в комментарии.
Сохраните только grades.json как массив из 35 объектов вида {"id": 0, "grade":"111", "note":""}. Порядок оценок — ровно как в рубрике. Комментарий можно не заполнять.
"""


def data(model_dir):
    from ufal.udpipe import Pipeline, Model
    import hashlib
    from .screen import SOURCES, UD_SHA
    model = model_dir/"english-ewt.udpipe"
    if hashlib.sha256(model.read_bytes()).hexdigest() != UD_SHA:
        raise ValueError("Different UDPipe weights")
    weights = Model.load(str(model))
    pipe = Pipeline(weights,"tokenize",Pipeline.DEFAULT,Pipeline.DEFAULT,"conllu")
    items = [r for r in map(json.loads, SOURCES.read_text().splitlines()) if r["index"] < 2]
    random.Random(470201).shuffle(items)
    edits = json.loads((HERE/"edits.json").read_text())
    rows = []
    for label, item in zip("ABCD", items, strict=True):
        lines = re.findall(r"^# text = (.*)", pipe.process(item["text"]), re.M)
        if len(edits[label]) != min(9,len(lines)):
            raise ValueError(label)
        rows.append(dict(label=label, id=item["id"], model=item["model"],
                         original=lines, edits=edits[label]))
    return rows


def packet(rows):
    entries = []
    rng = random.Random(470202)
    for row in rows:
        lines = row["original"]
        for i, edit in enumerate(row["edits"]):
            pair = [lines[i],edit]
            rng.shuffle(pair)
            entries.append(((row["label"],i),dict(before=lines[i-1] if i else "", A=pair[0],
                         B=pair[1], after=lines[i+1] if i+1<len(lines) else "")))
    rng.shuffle(entries)
    return [dict(id=i,**v) for i,(_,v) in enumerate(entries)], {i:k for i,(k,_) in enumerate(entries)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parser",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    records, _ = packet(data(args.parser))
    assert len(records) == 35
    (args.output/"items.json").write_text(json.dumps(records,indent=2,ensure_ascii=False)+"\n")
    (args.output/"RUBRIC.md").write_text(RUBRIC)
