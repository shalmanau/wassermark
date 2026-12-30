"""Public dev probe on an instruction-tuned local-size model. No secret in prompts."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from scripts.pack_kernel import build

PROMPT="""Ты редактор. Прочти весь отрывок и составь таблицу точечных правок для его стилистической редактуры.
Нужно как можно больше независимых мест в разных частях текста, желательно 25–35. Пропускай сомнительные места.
Любую правку можно применить отдельно или вместе с остальными. Вариант должен в точности сохранять смысл, тон, все факты и оценки. Оставь все имена, числа, названия, цитаты, термины неизменными.
Только строки вида
исходный фрагмент | новый фрагмент
Слева и справа только изменяемые слова, от 1 до 8 слов, без точки в конце. Слева копируй дословно. Не приводи всё предложение, не давай пояснений. Если в одном месте возможно несколько вариантов, повторяй левый столбец."""
EXAMPLES="""
Пример формата для другого текста
Дом находится у леса. Он был построен по проекту известного в то время архитектора.
находится | расположен
у леса | рядом с лесом
известного в то время | известного тогда
известного в то время | в ту пору известного"""
SLANTS=('Ищи короткие равнозначные обороты, синонимы и варианты выражения действия.',
        'Ищи равнозначные грамматические конструкции, изменения порядка слов и служебных оборотов.')


def tasks(source):
    index=json.loads(Path('research/meaning_studio/dev.json').read_text())
    for row,check in zip(json.loads(source.read_text()),index,strict=True):
        text=row.pop('text')
        if row!=check or sha256(text.encode()).hexdigest()!=check['sha256']:
            raise ValueError('only the registered public development documents')
        for i,job in enumerate(SLANTS):
            for example in (0,1):
                instruction=PROMPT+'\n'+job+(EXAMPLES if example else '')+'\n\nТекст для редактуры'
                yield dict(id=f"{row['id']}/{i}/{example}",input=text,instruction=instruction,limit=768)


def pack(src,dest,user):
    opts=json.loads(Path('research/rewriter4/gpu.json').read_text())
    data=dest.parent/'m128-dev.jsonl'
    data.parent.mkdir(parents=True,exist_ok=True)
    data.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in tasks(src)))
    opts['args'][-1]=sha256(data.read_bytes()).hexdigest()
    print(opts['args'][-1],len(data.read_text().splitlines()),flush=True)
    build(dest,user,'wassermark-paragraph-edits',data={'questions.jsonl':data},**opts)


if __name__=='__main__':pack(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
