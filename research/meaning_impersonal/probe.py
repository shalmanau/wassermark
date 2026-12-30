"""Conservative one-way change with a retained patient and omitted agent."""
from pathlib import Path
import json
import re
import sys
from wassermark.meaning_editor import sentences
from wassermark.meaning_syntax import _load,_TOKEN,_morphology,_inflect
from wassermark.meaning_constructions import _np,_children,_role,_feat

EXCLUDE=re.compile(r'''[«»"“”!?;:()\[\]<>]|\b(?:ли|ни|же|не|только|якобы|именно|как|лишь|без|вроде|вероятно)\b''',re.I)


def convert(parser,s):
    if EXCLUDE.search(s) or ',' in s or '.' in s[:-1]:return
    spans=list(_TOKEN.finditer(s))
    if not 4<=len(spans)<=42:return
    tree=parser.parse(tuple(m.group() for m in spans))
    if not tree:return
    k=next(i for i,t in enumerate(tree) if t.head==-1)
    head=tree[k]
    if not (head.pos=='VERB' and _feat(head,'Voice')=='Pass' and _feat(head,'Variant')=='Short'
            and _feat(head,'Tense')=='Past' and _feat(head,'Aspect')=='Perf' and k>=2):return
    if not (tree[k-1].lemma=='быть' and tree[k-1].head==k and 'Tense=Past' in tree[k-1].feats):return
    if any((n.rel=='obl:agent' or n.rel.split(':')[0] in ('conj','ccomp','advcl','acl','parataxis')
            or _feat(n,'Case')=='Ins' and n.pos in ('NOUN','PROPN','PRON') and not _children(tree,i,'case'))
           for i,n in enumerate(tree)):return
    subj=_children(tree,k,'nsubj')
    if len(subj)!=1 or _feat(tree[subj[0]],'Case')!='Nom':return
    p=subj[0]
    word=tree[p]
    if word.pos=='PRON':
        if _feat(word,'Person')!='3' or any(n.head==p for n in tree):return
        form=_inflect(word.word,{'NPRO','nomn'},{'NPRO','accs'})
        if not form:return
        ids=[p]
    else:
        patient=_np(tree,p,'accs')
        if not patient:return
        ids,form=patient
        if _feat(word,'Animacy')!='Anim' and word.pos!='PROPN':return
    if ids[-1]!=k-2:return
    action=_inflect(head.word,{'PRTS','past','perf'},{'VERB','past','perf','indc','plur'})
    if not action:return
    if not ids[0]:
        form=form[0].upper()+form[1:]
    new=s[:spans[ids[0]].start()]+form+' '+action+s[spans[k].end():]
    check=parser.parse(tuple(_TOKEN.findall(new)))
    if len(check)!=len(tree)-1 or check[k-1].head!=-1 or check[k-1].lemma!=head.lemma:return
    if check[p].head!=k-1 or check[p].rel!='obj' or _feat(check[p],'Case')!='Acc':return
    if _children(check,k-1,'nsubj') or 'Number=Plur' not in check[k-1].feats:return
    for i,x in enumerate(tree):
        if i in ids or i in (k,k-1):continue
        y=check[i if i<k else i-1]
        if (x.lemma,x.rel,x.head-int(x.head>=k))!=(y.lemma,y.rel,y.head):return
    return new


if __name__=='__main__':
    parser=_load('ru',Path(sys.argv[1]).resolve())
    results=[]
    for file in sys.argv[3:]:
        for row in json.loads(Path(file).read_bytes())[:6]:
            text=row.get('text') or ' '.join(row['sentences'])
            for offset,s in sentences(text):
                value=convert(parser,s)
                if value:
                    results.append(dict(doc=row['id'],offset=offset,source=s,proposal=value))
    Path(sys.argv[2]).write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')
    print(len(results))
