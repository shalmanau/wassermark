"""One fixed key, first mixed profile, h. Keep both review packets and key local."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from random import Random
from time import process_time

from wassermark.wordcode import words
from .morph import Editor, MODES
from .news import save, unserial, valid
from .reader import demo_shift
from .search import restore, write
from .stream import PRIMARY, read


SEED = 75201
REVIEWERS = ("coord","methods","diffusion")
RUBRIC = """# Независимое чтение редакций

Читай только этот файл и items.json. Для каждого id даны исходный отрывок src
и редакция alt. Первоначальные сообщения, заголовки и внешние справки не нужны.
Учитывай весь контекст отрывка. Не штрафуй за дефекты исходника, если редакция
их не усугубила. Оцени четыре признака, 1 если выполнен, 0 при сомнении.

1. Не изменились факты, время, роли, отрицание, степень уверенности, отношение автора и явные ограничения.
2. Не возникло ошибок русской грамматики, управления, согласования, регистра или пунктуации.
3. Сохранилась подача информации. В частности, не сменился смысловой акцент на участнике,
   обстоятельстве либо контрасте. Ссылка на ранее сказанное читается по-прежнему.
4. Редакция естественна в контексте всего отрывка, без канцелярского нагромождения или неловкой инверсии.

Сохрани рядом grades.json в исходном порядке как массив
[{"id":1,"grade":"1111","note":""}]. Для каждого нуля нужна причина
по-русски без упоминания конкретных слов, имён, чисел, фактов или тем исходника.
Не угадывай методы и не публикуй тексты. После записи сообщи о готовности.

Источник — авторы Викиновостей на русском языке, ссылки в поле credit.
Материал из Fumika/Wikinews-multilingual, локальные редакции порядка слов.
https://huggingface.co/datasets/Fumika/Wikinews-multilingual
https://creativecommons.org/licenses/by/2.5/
"""


def diagnostic(groups,budget):
    idx = []
    remaining = budget
    for row in groups:
        j = next((j for j,v in enumerate(row) if j and v.edits<=remaining),0)
        remaining -= row[j].edits
        idx.append(j)
    return tuple(idx)


def changed(source,output):
    return valid(source,output) and all((
        read(output,SEED,PRIMARY,demo_shift(SEED,PRIMARY.p))=="h",
        read(" ".join(words(output)),SEED,PRIMARY,demo_shift(SEED,PRIMARY.p))=="h"))


def pack(home,editor):
    entries = json.loads((home/"private.json").read_text())
    shift = demo_shift(SEED,PRIMARY.p)
    account = []
    for reviewer,name in enumerate(REVIEWERS):
        todo = []
        refs = {}
        for r in entries[2*reviewer:2*reviewer+2]:
            source = r["text"]
            budget = len(words(source))//4
            named = editor.spans(source)
            for mode in MODES:
                groups = unserial(r["variants"][mode])
                start = process_time()
                written = write(groups,SEED,PRIMARY,shift,"h",budget)
                elapsed = process_time()-start
                rec = dict(index=r["id"],mode=mode,attempt=written is not None,verified=False,
                           reviewer=name,item=None,cpu=round(elapsed,7))
                account.append(rec)
                if written is not None:
                    price,path = written
                    after = restore(groups,path)
                    assert changed(source,after)
                    rec.update(edits=price,whole_names_match=editor.spans(after)==named,
                               path=list(path))
                    rec["verified"] = rec["whole_names_match"]
                if not rec["verified"]:
                    path = diagnostic(groups,budget)
                    after = restore(groups,path)
                    rec.update(diagnostic_edits=sum(row[j].edits for row,j in zip(groups,path)),
                               diagnostic_names_match=editor.spans(after)==named)
                if after==source:
                    continue
                assert valid(source,after)
                pair = r["id"],after
                if pair not in refs:
                    refs[pair] = []
                    todo.append((pair,dict(src=source,alt=after,credit=r["url"])))
                refs[pair].append(rec)
        Random(75241+reviewer).shuffle(todo)
        for i,(pair,obj) in enumerate(todo,1):
            obj["id"] = i
            for rec in refs[pair]:
                rec["item"] = i
        folder = home/"blind"/name
        folder.mkdir(parents=True,exist_ok=True)
        if (folder/"grades.json").exists():
            raise ValueError("use a new folder for replication")
        (folder/"RUBRIC.md").write_text(RUBRIC)
        save(folder/"items.json",[x for _,x in todo])
        print(name,len(todo),hashlib.sha256((folder/"items.json").read_bytes()).hexdigest(),flush=True)
    save(home/"mapping.json",account)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("natasha","udpipe","home"):
        cli.add_argument(name,type=Path)
    args = cli.parse_args()
    pack(args.home,Editor(args.natasha,args.udpipe,args.home/"order.json"))
