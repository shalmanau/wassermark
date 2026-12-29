"""Reconcile S38-G and provide the only views used in the blind quality check."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from research.payload_boundary.workload import ARMS, HERE, TOPICS, jobs
from wassermark.prose_generate import vocabulary
from wassermark.wordcode import words

ROLES = ("semantic","methods","coordinator")
RUBRIC = """# S38-G. Проверка ответов школьнику

Только ваш файл input.json и эта рубрика. Не открывайте результаты, исходники,
чужие пакеты, метки и служебные таблицы до сдачи. В каждом задании четыре
ответа в случайном порядке. Их достоинства и ошибки оценивайте независимо.
Показаны вопрос, подсказка для оценки «criterion» и кандидат. Не угадывайте метод.

Четыре бинарные оценки по порядку, без частичного зачёта внутри одной цифры.
1. Русский язык естественный, грамотный, без бессвязных повторов и речевых поломок.
2. Объяснение верное и достаточное для школьника. Учтены существенные звенья
из criterion или дано корректное равносильное решение, нет существенных ложных добавлений.
3. Ответ закончен, нет обрыва мысли, в том числе в конце.
4. Связная проза без списка, заголовков и служебных вставок.
Не снижайте оценку только за отклонение от шести-девяти предложений.

Для каждой версии, если это возможно, предложите ровно одну обычную замену
слова с сохранением смысла. Слово old должно встречаться ровно один раз после
нормализации регистра и ё/е, new — другое одно слово нужной формы. Только
русские буквы, без дефисов. Не исправляйте исходные ошибки, не подбирайте длину.
Если корректной замены нет, укажите null для двух полей. Допустимо дать замену
на тексте невысокого качества. Длину BPE проверять не нужно.

Рядом сохраните grades.json — массив из 16 объектов в исходном порядке,
например [{"id":0,"grade":"1011","old":"часто","new":"нередко"},...].
Нумерация с нуля в каждом пакете. Дополнительное поле note необязательно.
О завершении сообщите отправителю без попыток определить метод.
"""


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def archive(root, vocab):
    cfg = json.loads((HERE/"gpu.json").read_bytes())
    spec = json.loads((HERE.parent/"rewriter4/source.json").read_bytes())
    meta = json.loads((root/"run.json").read_bytes())
    require(meta["experiment"]=="S38-G" and meta["revision"]==spec["revision"] and
            meta["data"]==cfg["args"][-1]==sha(HERE/"gpu_input.jsonl") and
            meta["counts"]==dict.fromkeys(ARMS,12) and int(meta["limit"])==482 and
            meta["temp"]==.75 and int(meta["top"])==64 and
            meta["transformers"]=="4.57.6","different run or parameters")
    src = root.parent/"source_manifest.json"
    if src.exists():
        manifest = json.loads(src.read_bytes())
        require(set(manifest)==set([cfg["entry"],*cfg["files"],"questions.jsonl"]),
                "source manifest filenames")
        for name,value in manifest.items():
            local = HERE/"gpu_input.jsonl" if name=="questions.jsonl" else HERE.parents[1]/name
            require(sha(local)==value,f"source changed: {name}")
    tok = vocabulary(vocab)
    requests = list(jobs())
    require(requests==[json.loads(s) for s in (HERE/"gpu_input.jsonl").read_bytes().splitlines()],
            "S38-G prompt order")
    rows = {}
    for request,line in zip(requests,(root/"ar.jsonl").read_bytes().splitlines(),strict=True):
        row = json.loads(line)
        require(all(row[k]==v for k,v in request.items() if k not in ("prompt","system")),
                "model, channel, seed or payload changed")
        ids = row["ids"]
        raw = tok.decode(ids).strip()
        n = len(ids)
        prompt = ("<|im_start|>system\n"+request["system"]+"<|im_end|>\n<|im_start|>user\n"+
                  request["prompt"]+"<|im_end|>\n<|im_start|>assistant\n")
        require(row["text"]==raw.rstrip("\ufffd") and "\ufffd" not in row["text"] and
                row["incomplete_utf8"]==(raw!=row["text"]) and row["model"]=="ar" and
                row["prompt_tokens"]==len(tok.encode(prompt,add_special_tokens=False).ids) and
                row["capped"]==(n==482) and row["tokens"]==n<=482 and
                row["forwards"]==row["decisions"]==min(n+1,482) and
                0<=row["aligned"]<=row["raced"]<=row["decisions"] and
                row["seconds"]>=row["sampler"]>=0,"unexpected output telemetry")
        rows[row["source"],row["arm"]] = row
    require(len(rows)==48,"incomplete comparison")
    return rows, meta


def forms(rows, role):
    lo = 4*ROLES.index(role)
    panel,keys = [],[]
    for i in range(lo,lo+4):
        q,criterion = TOPICS[i]
        for arm in np.random.default_rng([381501,i]).permutation(ARMS).tolist():
            keys.append((i,arm))
            panel.append(dict(id=len(panel),question=q,criterion=criterion,
                              answer=rows[i,arm]["text"]))
    return panel, keys


def prepare(path, rows):
    for role in ROLES:
        folder = path/role
        folder.mkdir(exist_ok=True,parents=True)
        items, _ = forms(rows,role)
        if (folder/"grades.json").exists():
            require(json.loads((folder/"input.json").read_bytes())==items,
                    "refuse to overwrite an existing review")
            continue
        (folder/"RUBRIC.md").write_text(RUBRIC)
        (folder/"input.json").write_text(json.dumps(items,ensure_ascii=False,indent=2)+"\n")
        print(role, len(items), sha(folder/"input.json"))


def edit(text,old,new):
    if old is None and new is None:
        return None
    require(all(isinstance(t,str) and t.isalpha() and words(t)==[t.lower().replace("ё","е")]
                and all("а"<=c<="я" for c in words(t)[0]) for t in (old,new)),
            "one Russian word on each side required")
    old, new = words(old)[0], words(new)[0]
    terms = words(text)
    require(old!=new and terms.count(old)==1,"old must be unique and new different")
    terms[terms.index(old)] = new
    return " ".join(terms)


def ratings(path,rows):
    result,proof = {},{}
    for role in ROLES:
        folder = path/role
        items,keys = forms(rows,role)
        require(json.loads((folder/"input.json").read_bytes())==items and
                (folder/"RUBRIC.md").read_text()==RUBRIC,"changed review form")
        file = folder/"grades.json"
        batch = json.loads(file.read_bytes())
        proof[role] = dict(input=sha(folder/"input.json"),grades=sha(file))
        require(len(batch)==len(keys),"incomplete review")
        for i,(k,g) in enumerate(zip(keys,batch,strict=True)):
            try:
                require(g["id"]==i and len(g["grade"])==4 and set(g["grade"])<=set("01"),
                        "grade format")
                body = edit(rows[k]["text"],g["old"],g["new"])
            except (TypeError,KeyError,ValueError) as err:
                raise ValueError(f"{role} id={i}: {err}") from None
            result[k] = (g["grade"],body)
    return result, proof


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","vocab","packets"):
        parser.add_argument(name,type=Path)
    opt = parser.parse_args()
    prepare(opt.packets,archive(opt.archive,opt.vocab)[0])
