"""Portable examples. The site neither loads nor knows any of these files."""
from pathlib import Path
import json
import sys
import re
from research.meaning_transfer_long.archive import pack
from research.meaning_transfer_news.measure import api,digest
from wassermark.meaning_provider import _whole, proposals

HERE=Path(__file__).parent
CODE='036cf7c6aea61b1f'


def text_pairs(source, raw):
    """Bind positional proposals to the original words, including repeated spans."""
    pairs=[]
    for row in json.loads(raw):
        a,b=row['start'],row['end']
        assert row['kind']=='model' and 0<=a<b<=len(source)
        old=source[a:b]
        # The provider counts whole-word matches, including overlapping ones.
        positions=[m.start() for m in re.finditer('(?='+re.escape(old)+')', source)
                   if _whole(source,m.start(),m.start()+len(old))]
        assert a in positions
        pair=dict(old=old,new=row['text'],cost=row.get('cost',1))
        if len(positions)>1:
            pair['occurrence']=positions.index(a)+1
        pairs.append(pair)
    result=json.dumps(pairs,ensure_ascii=False,indent=2)+'\n'
    assert proposals(source,raw.encode())==proposals(source,result.encode())
    return result


def build(w,folder,port):
    folder.mkdir(exist_ok=True)
    records={d['id']:d for label in ('test','testlong','joint') for d in json.loads((w/(label+'.json')).read_text())}
    news={r['lang']+'-'+str(r['index']):r for r in json.loads((HERE.parent/'meaning_transfer_long/index.json').read_text())}
    files={}
    sources=[]
    checks=[]
    def article(group,name,variants):
        if name in records:
            r=records[name]
            s=r['text']
            license='Википедия, CC BY-SA 3.0'
        else:
            r=news[name]
            s=(w/'news141'/(name+'.txt')).read_text()
            license='Викиновости, CC BY 2.5'
        assert digest(s)==r['sha256']
        sources.append(f"- {group} · [{r['title']}](<{r['url']}>) · {license}")
        files[group+'/source.txt']=s
        if variants:
            raw=(w/variants/(name+'.json')).read_text()
            files[group+'/edits.json']=text_pairs(s,raw) if name in records else raw
    def output(group,which,path,message,*,alter=False):
        s=path.read_text()
        if alter:
            before=s
            for old,new in [('известный врач','известный доктор'),('точно указать','точно назвать'),
                            ('Затем Эллиотт','Далее Эллиотт')]:
                assert s.count(old)==1
                s=s.replace(old,new,1)
            assert sum(a!=b for a,b in zip(s.split(),before.split(),strict=True))==3
        # The examples work even with only ordinary ASCII spaces.
        s=s.replace('\u00a0',' ').replace('\u202f',' ').replace('\t',' ')
        assert all(c.isprintable() or c=='\n' for c in s)
        assert not re.search(r'[\u034f\u115f\u1160\u2800\u3164\uffa0]',s)
        name=group+'/'+which+'.txt'
        files[name]=s
        variants=files.get(group+'/edits.json')
        if variants and not alter:
            # Exercise the same import and blind read as a recipient of the archive.
            size={'hex64':True} if which=='number' else {}
            fresh=api(port,'hide',text=files[group+'/source.txt'],message=message,proposals=variants,**size)
            assert fresh.get('ok'),(name,fresh.get('detail'))
            assert api(port,'reveal',text=fresh['text']).get('message')==message,name
        result=api(port,'reveal',text=s)
        assert result.get('message')==message,(name,result.get('detail'))
        assert api(port,'reveal',text=' '.join(s.upper().replace('Ё','Е').split())).get('message')==message
        print(name,len(s),message,result['corrected'],flush=True)
        checks.append(f'| `{name}` | `{message}` |')
    name='wiki-4538051'
    article('01-short',name,'teacher')
    output('01-short','marked',w/'web140'/(name+'-h.txt'),'h')
    output('01-short','word',w/'web147'/(name+'-3.txt'),'маяк')
    name='wiki-4627809'
    article('02-review',name,'teacher-long')
    output('02-review','marked',w/'web140'/(name+'-да.txt'),'да')
    output('02-review','edited',w/'web140'/(name+'-да.txt'),'да',alter=True)
    output('02-review','number',w/'web140'/(name+'-'+CODE+'.txt'),CODE)
    for group,name in [('03-ru','ru-7469'),('04-en','en-7509')]:
        article(group,name,'answers141')
        output(group,'number',w/'web141'/(name+'-'+CODE+'.txt'),CODE)
        output(group,'phrase',w/'web147'/(name+'-6.txt'),'кофе в пять')
    name='wiki-4842882'
    article('05-local',name,None)
    output('05-local','number',w/('v62-browser-'+name+'.txt'),CODE)
    files['README.md']='''# Wassermark. Текст и сообщение

## Для чтения

Откройте любой файл с результатом, например `02-review/edited.txt`.
Скопируйте **только содержимое** в поле «Текст» и нажмите «Извлечь».
Оставьте поле «Сообщение» пустым. Не нужно загружать исходник,
модель, варианты или выбирать размер. В двух файлах marked.txt и
edited.txt из раздела 02 отличаются три слова. В обоих читается «да».

## Для записи своего сообщения

1. Вставьте содержимое source.txt в поле «Текст».
2. Для папок 01–04 откройте «Варианты от своей модели», нажмите
   «Загрузить JSON» и выберите edits.json из той же папки. В этом
   файле только возможные редакторские правки, сообщения там нет.
   Его можно просмотреть и убрать неудачные варианты. Для папки 05
   потребуется встроенная модель. Загрузка JSON там не нужна.
3. Введите своё сообщение. Начните с короткого слова. Для номера из
   16 шестнадцатеричных цифр выберите «64 бита · HEX». Нажмите
   «Спрятать» и перечитайте результат. Другой набор слов или другое
   сообщение могут не поместиться.
4. Для новой статьи запросите собственные варианты кнопкой «Скопировать
   запрос». Предварительно убедитесь, что доверяете редактору исходник.
   При смене исходного текста список сбрасывается.

**Если вы изменили статью, запросите варианты заново.** Это относится
и к примерам 01 и 02. Даже при точном совпадении отдельных фраз старые
правки могут исказить смысл. Например, в 01 есть замена «Его мать» на
«Мать Гровера». Если вы поменяли имя героя, эта правка вернёт прежнее имя.

Это отобранные успешные демонстрации. Они не отражают частоту неудач.
Исходные тексты могут содержать ошибки. Варианты подготовлены ИИ,
не гарантируют сохранности всех оттенков смысла и не шифруют данные.

## Ответы для самопроверки

| Файл | Точное сообщение |
| --- | --- |
'''+'\n'.join(checks)+'''

## Источники и условия

Авторы оригиналов — участники соответствующих статей Википедии
и Викиновостей. Снимки [Wikimedia](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.ru)
и [Fumika](https://huggingface.co/datasets/Fumika/Wikinews-multilingual/tree/a77f72fe12cdba09b1d5819876520671706a1529).
Взяты цельные материалы или последовательные абзацы, изменены некоторые
формулировки и обычные пробелы. В edited.txt ещё раз заменены три слова.
Тексты и адаптации Википедии распространяются по [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/),
Викиновостей согласно карточке набора по [CC BY 2.5](https://creativecommons.org/licenses/by/2.5/).
История вкладов доступна по ссылкам на соответствующие страницы.

'''+'\n'.join(sources)+'\n'
    pack(files,folder.with_suffix('.zip'))
    for name,value in files.items():
        path=folder/name
        path.parent.mkdir(exist_ok=True)
        path.write_text(value)


if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
