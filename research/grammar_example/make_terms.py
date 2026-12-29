"""Generate fixed EN and inflected RU forms once. No stemmer in the detector."""
from hashlib import sha256
import json
from pathlib import Path
import unicodedata

import pymorphy3

HERE = Path(__file__).parent
OUTPUT = HERE.parents[1] / "src/wassermark/grammar_example.json"
MORPH = pymorphy3.MorphAnalyzer()
ROLES = ("event","state","person","feature","object","place")
GENDER = ("masc","femn","neut")


def norm(value):
    return unicodedata.normalize("NFC", value.casefold()).replace("ё","е")


def parse(ru,adjective):
    expected = ("PRTF","ADJF") if adjective else ("NOUN",)
    analyses = [p for p in MORPH.parse(ru) if p.tag.POS in expected and "nomn" in p.tag]
    return analyses[0]


def form(base, tags):
    parsed = base.inflect(tags)
    if parsed is None:
        raise ValueError(f"No {tags} for {base.word}")
    return parsed.word


def item(role,line):
    fields=line.split()
    if len(fields)==2:
        fields.append("*")
    en, ru, tag, en_alt, ru_alt = (fields+["-","-"])[:5]
    adj = role in ("state","feature")
    base = parse(ru,adj)
    alts = {norm(en),norm(ru)}
    if en_alt!="-":
        alts.update(norm(w) for w in en_alt.split("/"))
    forms = [base] + ([] if ru_alt=="-" else [parse(w,adj) for w in ru_alt.split("/")])
    for parsed in forms:
        for alt in parsed.lexeme:
            if alt.tag.POS in ("NOUN","PRTF","ADJF") and "Supr" not in alt.tag:
                alts.add(norm(alt.word))
    result = dict(en=en,ru=ru,tag=tag)
    if role=="state":
        result["forms"]=[form(base,{"nomn","sing",g}) for g in GENDER[:2]]
    elif role=="feature":
        result["forms"]=[form(base,{"accs","sing",g,*(["inan"] if g=="masc" else [])})
                         for g in GENDER]
    elif role in ("event","place"):
        result["form"]=form(base,{"gent","plur" if "Pltm" in base.tag else "sing"})
    else:
        gender = base.tag.gender
        if "ms-f" in base.tag:
            gender="masc"
        result["g"]=GENDER.index(gender)
        result["form"]=form(base,{"accs" if role=="object" else "nomn","sing"})
        if role=="person" and result["g"]==2:
            raise ValueError("Missing subject agreement")
    for word in result.get("forms", [result.get("form")]):
        assert norm(word) in alts
    result["aliases"]=sorted(alts)
    return result


def make():
    blocks = (HERE/"terms.txt").read_text().split("[")[1:]
    lex = {}
    out = []
    for part, role in zip(blocks, ROLES, strict=True):
        header, *lines = part.strip().splitlines()
        assert header==role+"]" and len(lines)==67
        rows = [item(role,line) for line in lines]
        for j,r in enumerate(rows):
            for word in r["aliases"]:
                if not word.isalpha() or lex.setdefault(word,(role,j))!=(role,j):
                    raise ValueError(f"Bad alias {word} in {role}/{j} known as {lex.get(word)}")
        out.append(rows)
    text = "[\n" + ",\n".join("[\n"+",\n".join(json.dumps(r,ensure_ascii=False,separators=(",",":")) for r in rows)+"\n]" for rows in out)+"\n]\n"
    OUTPUT.write_text(text)
    print("Forms",len(lex),"SHA256",sha256(OUTPUT.read_bytes()).hexdigest())


if __name__=="__main__":
    make()
