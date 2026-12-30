"""Generate private tasks for the previously disclosed six dev excerpts only."""
from pathlib import Path
import hashlib
import json
import sys
from scripts.pack_kernel import build
from wassermark.meaning_editor import sentences

INTENTS = (
    "Сделай лёгкую рерайтерскую правку. Замени два или три оборота точными и привычными в этом контексте синонимами.",
    "Перескажи нейтральным языком справочной статьи. Измени формулировки в каждом обороте, где это возможно.",
    "Перефразируй сказуемые и связанные с ними выражения. Сохрани структуру исходного предложения.",
    "Выполни очень аккуратную стилистическую правку. Измени форму выражения времени, обстоятельств и дополнений там, где это не влияет на тон и значение.",
    "Перепиши предложение для публикации. Сохраняя порядок фактов, вырази их другими фразами. Избегай канцеляризмов и неестественных оборотов.",
)

RULE = (" Точно сохрани все мысли, имена, названия, числа и даты, причинные связи, оговорки, "
        "модальность и отношение автора. Не удаляй и не дописывай сведения. Если это невозможно, "
        "оставь исходную фразу. Выведи одно предложение без примечаний и пояснений.")


def tasks(source):
    index=json.loads(Path('research/meaning_studio/dev.json').read_text())
    for row,check in zip(json.loads(source.read_text()),index,strict=True):
        text=row.pop('text')
        if row!=check or hashlib.sha256(text.encode()).hexdigest()!=check['sha256']:
            raise ValueError('only the registered public development documents')
        for i,(_,s) in enumerate(sentences(text)):
            for j,request in enumerate(INTENTS):
                yield dict(id=f"{row['id']}/{i}/{j}",input=s,instruction=request+RULE,limit=224)


def package(source,dest,account):
    opts=json.loads(Path('research/rewriter4/gpu.json').read_text())
    data=dest.parent/'m118-dev.jsonl'
    data.parent.mkdir(parents=True,exist_ok=True)
    data.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in tasks(source)))
    opts['args'][-1]=hashlib.sha256(data.read_bytes()).hexdigest()
    print(opts['args'][-1],len(data.read_text().splitlines()),flush=True)
    build(dest,account,'wassermark-local-fragments',data={'questions.jsonl':data},**opts)


if __name__=='__main__':package(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
