"""Bundle only the public articles, plain prompts and raw responses used in S141."""
from pathlib import Path
import sys
import json
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from .measure import HERE, inputs, digest


def pack(entries,output):
    checksum=[]
    for name,value in sorted(entries.items()):
        assert isinstance(value,str) and not name.startswith('/') and '..' not in name
        assert 'KAGGLE_API_TOKEN' not in value and '-----BEGIN PRIVATE' not in value
        checksum.append(f'{digest(value)}  {name}\n')
    entries['SHA256SUMS']=''.join(checksum)
    with ZipFile(output,'w') as bundle:
        for name,value in sorted(entries.items()):
            item=ZipInfo(name,(2026,12,31,0,0,0))
            item.compress_type=ZIP_DEFLATED
            item.external_attr=0o600<<16
            bundle.writestr(item,value.encode())
    with ZipFile(output) as bundle:
        assert bundle.testzip() is None
        for name,value in entries.items():assert bundle.read(name).decode()==value
    print(output,len(entries),digest(output.read_bytes()),flush=True)


def build(w,output):
    entries={}
    docs=json.loads((HERE/'result.json').read_text())
    refs={row['name']:row for row in docs['rows']}
    notes=['# Викиновости. Входы редактора S141\n',
          'Авторы — участники соответствующих Викиновостей. Снимок [Fumika](https://huggingface.co/datasets/Fumika/Wikinews-multilingual/tree/a77f72fe12cdba09b1d5819876520671706a1529) распространяется по [CC BY 2.5](https://creativecommons.org/licenses/by/2.5/). Сохранены исходники после объединения строк, запросы на переформулировку и ответы ИИ. Содержимое исходных статей не проверено.\n']
    for name,s,item in inputs(w):
        folder='news138' if item.get('skipped') else 'news141'
        entries[folder+'/'+name+'.txt']=s
        for stem,ext,key in [('requests141','txt','prompt'),('answers141','json','response')]:
            path=stem+'/'+name+'.'+ext
            v=(w/path).read_text()
            assert digest(v)==refs[name][key]
            entries[path]=v
        notes.append(f"- {name} [{item['title']}](<{item['url']}>)")
    notes.extend(['','Для воспроизведения запустите в корне репозитория в отдельном терминале',
        '```bash','python -m wassermark.meaning_app --manual --port 3033','```',
        'После распаковки этого ZIP в WORK используйте',
        '```bash','python -m research.meaning_transfer_long.measure "$WORK" 3033','```',
        'Для S147 нужны также наборы S127 и S130. Текст en-6804 относится к дополнительной проверке исправления.'])
    entries['NEWS141.md']='\n'.join(notes)+'\n'
    pack(entries,output)


if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]))
