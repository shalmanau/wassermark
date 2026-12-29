"""Create masked pairs and, in a separate run, join their locked reviews."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random

from .run import read, save


GROUPS = {"coord":(3,6), "methods":(2,5), "diffusion":(1,4)}
CRITERIA = """# Редакторская оценка

Прочти только эти правила и items.json. Перед тобой пары вымышленных биографий.
Для каждой сравни результат с данным исходником, без поиска других сведений.
Оцени каждую пару отдельно, даже при знакомом источнике. Ставь три цифры, 1
означает успех, 0 означает провал. При существенном сомнении ставь 0.

1. Полностью сохранены факты, роли, хронология, оценки, сила и оттенки утверждений.
2. Нет новой ошибки грамматики, словоупотребления, пунктуации или неясной отсылки.
3. Итог читается как естественная русская проза без натянутых сочетаний,
   странного порядка слов, лишней тяжеловесности и навязчивых повторов.

Рядом сохрани grades.json, массив в исходном порядке из объектов
{"id": 1, "grade":"111", "note":""}. Любой ноль требует короткого объяснения
с конкретным местом текста. Не пытайся определять условия получения вариантов.
"""


def pairs():
    sources = {d["id"]:d["text"] for d in read("source.json")}
    runs = defaultdict(list)
    for result in read("results.json"):
        for profile in ("one","agreed"):
            for t in result["all"][profile]["trials"]:
                key = result["id"],result["arm"],profile,t["seed"]
                if t["target"]:
                    runs[result["id"], t["text"]].append(key)
    for group,ids in GROUPS.items():
        queue = [(i,v) for i,v in runs if i in ids]
        Random(653366).shuffle(queue)
        items = [dict(id=j,source=sources[i],candidate=v)
                 for j,(i,v) in enumerate(queue,start=1)]
        yield group, items, [runs[pair] for pair in queue]


def blind(root):
    for group,items,_ in pairs():
        d = root/group
        d.mkdir(parents=True,exist_ok=False)
        (d/"RUBRIC.md").write_text(CRITERIA)
        save(d/"items.json",items)
        print(group,len(items))


def join(root):
    out = []
    for group,items,keys in pairs():
        folder = root/group
        assert json.loads((folder/"items.json").read_text()) == items
        grades = json.loads((folder/"grades.json").read_text())
        for item,grade,links in zip(items,grades,keys,strict=True):
            assert grade["id"] == item["id"]
            code = grade["grade"]
            assert len(code)==3 and set(code)<=set("01")
            note = grade.get("note","")
            assert code=="111" or note.strip()
            out.append(dict(links=links,grade=code,note=note))
    save(Path(__file__).parent/"grades.json",out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["blind","join"])
    cli.add_argument("directory",type=Path)
    args = cli.parse_args()
    (blind if args.action=="blind" else join)(args.directory)
