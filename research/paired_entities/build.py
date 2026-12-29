"""Generate the public bilingual table once. Dictionary lookup needs no NLP runtime."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import pymorphy3
from wassermark.entities import normalize as norm

HERE=Path(__file__).parent
OUTPUT=HERE.parents[1]/"src/wassermark/entities.json"
FILES=("people.txt","cities.txt","items.txt")


def expand(morph,form,category):
    variants={norm(form)}
    if not category and form[-1].casefold() not in "ая":
        # Some indeclinable personal names are predicted as geographical nouns.
        if form.casefold() in {"ингрид","мишель","изабель","исабель","рут","эстер","кармен",
                               "николь","элиз","кейт","айрин","грейс","грэйс",
                               "джезмин","жасмин","джасмин","карин","рейчел","рэйчел",
                               "клэр","элизабет","элис","хелен","луиз"}:
            return variants
    analyses=[a for a in morph.parse(form) if a.tag.POS=="NOUN" and "nomn" in a.tag]
    if not analyses:
        return variants
    target=("Name","Geox","inan")[category]
    noun=max(analyses,key=lambda a: (target in a.tag,a.score))
    for p in noun.lexeme:
        if ('plur' not in p.tag or 'plur' in noun.tag or category==2) and p.tag.case in {
            'nomn','gent','datv','accs','ablt','loct','loc2'}:
            variants.add(norm(p.word))
    return variants


def build():
    morph=pymorphy3.MorphAnalyzer()
    data=[]
    for category,source in enumerate(FILES):
        vocab=[]
        lookup=defaultdict(set)
        for line in (HERE/source).read_text().splitlines():
            if not line.strip():
                continue
            en,ru,*oblique=line.split()
            en=en.split("|")
            ru=ru.split("|")
            assert len(oblique)==bool(category) and all(t.isalpha() for t in en+ru+oblique)
            assert all(t.isascii() for t in en) and all(not t.isascii() for t in ru)
            variants={norm(w) for w in en+ru+oblique}
            for form in ru:
                variants.update(expand(morph,form,category))
            if category==2:
                for s in en:
                    suffix=("es" if s.endswith(("ch","s","sh","x")) else "s")
                    variants.add(s[:-1]+"ies" if s.endswith("y") and s[-2] not in "aeiou" else s+suffix)
            for s in variants:
                lookup[s].add(len(vocab))
            vocab.append(dict(en=en[0],ru=ru[0],form=oblique[0] if oblique else ru[0],
                              aliases=sorted(variants)))
        assert len(vocab)==160
        print(source,len(lookup),"collisions",[(k,sorted(v)) for k,v in lookup.items() if len(v)>1][:15])
        data.append(vocab)
    return data


if __name__=="__main__":
    data=build()
    raw=json.dumps(data,ensure_ascii=False,separators=(",",":"))+"\n"
    OUTPUT.write_text(raw)
    print("table sha256",hashlib.sha256(raw.encode()).hexdigest())
