"""Portable, attributable user examples with an independent natural edit and a failure."""
from pathlib import Path
import json
import sys
import zipfile
import hashlib
from .score import HERE,api,edit,load,hashdoc
CASES=[('04-short','da','32006240a',1),('16-long','da','810ea864d',3),('18-long','number','fae18caa0',1)]


def exported(reviewed,folder,port):
    refs={r['code']:r for r in load(HERE/'result.json')['rows']}
    edits={r['code']:r['edits'] for r in map(json.loads,(HERE/'three.jsonl').read_text().splitlines())}
    free={r['code']:r['free'] for r in map(json.loads,(HERE/'edits.jsonl').read_text().splitlines())}
    out=folder/'wassermark-try'
    out.mkdir(exist_ok=True)
    names=[]
    def add(name,s):
        names.append(name)
        (out/name).write_text(s)
    for i,(name,ident,key,num) in enumerate(CASES,1):
        a,b=reviewed/name,out/f'0{i}'
        b.mkdir(exist_ok=True)
        for f in ('source.txt','edits.json','README.md'):
            dest='SOURCE.md' if f=='README.md' else f
            contents=(a/f).read_text()
            if dest=='SOURCE.md':contents='# Источник\n\n'+contents.split('## Источник\n')[-1].strip()+'\n'
            add(f'0{i}/'+dest,contents)
        root=(a/(ident+'.txt')).read_text()
        expected=refs[key]['message']
        add(f'0{i}/marked.txt',root)
        actual=edit(root,edits[key][:num])
        add(f'0{i}/edited.txt',actual)
        assert not any(c in actual for c in ('\u200b','\u200d','\u2060','\u00ad','\ufeff'))
        for data in [root,actual,' '.join(actual.upper().replace('Ё','Е').split())]:
            r=api(port,'reveal',text=data)
            assert r.get('message')==expected,(key,r)
        msg=['# Изменения','',f'В обоих файлах должно читаться «{expected}».','',
             'В edited.txt независимый редактор предложил следующие замены.','']
        msg+=['- «'+x+'» → «'+y+'»' for x,y in edits[key][:num]]
        if i==2:
            cleaned=edit(root,free[key])
            assert not api(port,'reveal',text=cleaned).get('ok')
            add('02/lost.txt',cleaned)
            msg+=['','В lost.txt другой редактор изменил сразу несколько фрагментов. Чтение не удалось.','']
            msg+=['- «'+x+'» → «'+y+'»' for x,y in free[key]]
        if i==3:
            msg+=['','Это технический пример. У ИИ-рецензента есть замечания к стилю текста.']
        add(f'0{i}/CHANGES.md','\n'.join(msg)+'\n')
        print(key,expected,num,'ok')
    add('README.md', (HERE/'TRY.md').read_text())
    add('SHA256SUMS',''.join(hashdoc((out/name).read_text())+'  '+name+'\n' for name in sorted(names)))
    with zipfile.ZipFile(out.with_suffix('.zip'),'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in names:
            info=zipfile.ZipInfo('wassermark-try/'+name,(2026,12,31,0,0,0))
            z.writestr(info,(out/name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    print(hashlib.sha256(out.with_suffix('.zip').read_bytes()).hexdigest())


if __name__=='__main__':exported(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
