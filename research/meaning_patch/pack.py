"""One private CPU-side packer. Only the six already published development indices."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from scripts.pack_kernel import build
from wassermark.meaning_editor import sentences

TASKS=(
 'Подбери до четырёх независимых редакторских правок разных частей центральной фразы. Любой оборот должен остаться естественным для русской энциклопедии.',
 'Подбери до четырёх естественных вариантов порядка слов. Перемещай целые синтаксические группы, сохрани все слова и пунктуацию, можно исправить регистр.',
 'Дай до четырёх синтаксических перефразировок отдельных оборотов. Можно менять управление и форму глагола, не меняя роли, согласование, время и вид.',
 'Предложи до четырёх местных замен на точные синонимы или равнозначные обороты, подходящие по управлению и смыслу. Подходят и служебные слова.'
)
RULE=(' Работай только с центральным предложением. Левый и правый контекст менять запрещено. '
      'Оставь без изменений все факты, оттенки смысла, авторскую оценку, участников, термины, '
      'имена, цитаты, числа и названия. Каждая правка по отдельности должна давать корректное предложение. '
      'Выведи каждую замену в отдельной строке в формате точный исходный фрагмент => новый фрагмент. '
      'Слева и справа должно быть от одного до двенадцати слов, без нумерации, комментариев и кавычек. '
      'Не повторяй целое предложение. Если хороших вариантов нет, напиши пропуск.')


def tasks(source):
    index=json.loads(Path('research/meaning_studio/dev.json').read_text())
    for row,check in zip(json.loads(source.read_text()),index,strict=True):
        text=row.pop('text')
        if row!=check or sha256(text.encode()).hexdigest()!=check['sha256']:
            raise ValueError('wrong public sample')
        for i,(a,s) in enumerate(sentences(text)):
            template=('Слева: '+text[:a].strip()[-150:]+'\nЦентральное предложение: '+s+
                      '\nСправа: '+text[a+len(s):].strip()[:150])
            for j,request in enumerate(TASKS):
                yield dict(id=f"{row['id']}/{i}/{j}",input=template,instruction=request+RULE,limit=160)


def package(source,dest,account):
    opts=json.loads(Path('research/rewriter4/gpu.json').read_text())
    data=dest.parent/'m124-dev.jsonl'
    data.parent.mkdir(parents=True,exist_ok=True)
    data.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in tasks(source)))
    opts['args'][-1]=sha256(data.read_bytes()).hexdigest()
    print(opts['args'][-1],len(data.read_text().splitlines()),flush=True)
    build(dest,account,'wassermark-context-edits',data={'questions.jsonl':data},**opts)


if __name__=='__main__':package(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
