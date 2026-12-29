"""S24-T. Blind lexical audit on every source passing the strict baseline gate."""
from __future__ import annotations

import argparse
from pathlib import Path

from .drafts import HERE,dump,load,fingerprint
from .internal import material

RUBRIC = """
Оцени каждую предложенную единичную замену в исходном английском предложении. Проверяй по месту, как если бы заменили ровно одно указанное слово и сохранили всё остальное. Номер означает номер слова в предложении с единицы, без знаков препинания. Все варианты оцениваются по отдельности. Другие материалы и вычисленные результаты не нужны.

Засчитывай 1 только когда одновременно выполнены оба условия.
* Не меняется ни одно существенное утверждение, технический термин корректен, не изменились сила, направление, субъект и условия. Проверяй эквивалентность именно в данном контексте.
* После замены фраза звучит естественно на английском, грамматична, сочетание слов и стиль уместны. Это научно-популярное объяснение для подростка.

При сомнении или нарушении ставь 0. Не переоценивай достоверность исходника, если её не затрагивает правка. У каждого предложения пронумерованы альтернативы. Запиши рядом в grades.txt на строке соответствующего предложения одну группу нулей и единиц без пробелов, в том же порядке и без номера. Для строки без вариантов запиши один дефис. Никаких комментариев.
""".strip()


def approved():
    docs = material(HERE/"external_masked.jsonl")
    passed = load(HERE/"source_report.json")["rows"]
    valid = [doc for doc,r in zip(docs,passed,strict=True) if r["ok"]]
    if [doc["id"] for doc in valid]!=[3,4,13]:
        raise ArithmeticError("strict source gate changed")
    return valid


def positions(docs):
    for d in docs:
        for i,s in enumerate(d["slots"]):
            singles = [v for v in s["eligible"] if v["keep"] and len(v["edits"])==1]
            yield d["id"],i,s,singles[:6]


def packet(folder):
    lines = []
    total = 0
    for j,(_,_,s,opts) in enumerate(positions(approved()),1):
        lines.append(f'{j}. {s["body"]}{s["terminator"]}')
        edits = []
        for k,v in enumerate(opts,1):
            e, = v["edits"]
            old = s["body"][e["start"]:e["stop"]]
            assert s["body"][:e["start"]]+e["replacement"]+s["body"][e["stop"]:]==v["body"]
            edits.append(f'{k}) {old} [{e["loc"]+1}] → {e["replacement"]}')
            total += 1
        lines.append("    "+("   ".join(edits) or "—"))
        lines.append("")
    folder.mkdir(exist_ok=True,parents=True)
    (folder/"RUBRIC.md").write_text(RUBRIC+"\n")
    (folder/"items.txt").write_text("\n".join(lines))
    print("slots",len(lines)//3,"edits",total,fingerprint(folder/"items.txt"))


def graded(folder):
    out = []
    lines = (folder/"grades.txt").read_text().splitlines()
    for row,text in zip(positions(approved()),lines,strict=True):
        d,i,_,opts = row
        line = text.strip()
        if (len(line)!=len(opts) or set(line)-set("01")) if opts else (line!="-"):
            raise ValueError(f"grade length or characters at item {len(out)+1}")
        out.append(dict(id=d,slot=i,count=len(opts),samples=[v["sample"] for v in opts],
                        pass_mask=line if opts else ""))
    print("total",sum(len(s["pass_mask"]) for s in out),
          "passed",sum(s["pass_mask"].count("1") for s in out))
    dump(HERE/"t_reviews.json",dict(input=fingerprint(folder/"items.txt"),rows=out))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("mode",choices=("packet","grades"))
    args = p.parse_args()
    (packet if args.mode=="packet" else graded)(args.folder)
