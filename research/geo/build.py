"""Rebuild the public three-language city dictionary from a pinned Natural Earth layer."""
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import sys
import unicodedata

DATA="https://raw.githubusercontent.com/nvkelso/natural-earth-vector/ca96624a56bd078437bca8184e78163e5039ad19/geojson/ne_10m_populated_places.geojson"
DIGEST="9b8e3de09048ef00dfc70357dbb9fa324493f214b5e0ae4daf1aa79a8d10116b"
SIZES=((48,24),(460,140),(2800,660))
LETTERS=re.compile(r"[a-z]{4,}|[а-я]{4,}")
STOP=set(("north south northern southern latitude northward southward pole poles winter summer june december "
          "time name long used only tilt tilted year seasons year that earth light solar across "
          "from west east both because december about daylight longer days shorter nights axis clock "
          "near then first town cities hours examples take noon very line other know dark same "
          "these four between equator places city nice reading mobile names back different than "
          "нужно есть быть день света север летом лето зимой декабрь июнь зима время город больше "
          "страны северный южный другой земля солнце время года пример почему страна ветер вода "
          "южнее севернее февраля мая июня поле белый свет мир юга моря суша речка "
          "land sonne nord nordlich sudlich oder diese tage monaten langer kurzen jahr juni dezember").split())


def normalize(w):
    s=w.casefold().replace("ё","е")
    return ''.join(c if 'а'<=c<='я' else ''.join(t for t in unicodedata.normalize("NFD",c)
                   if not unicodedata.combining(t)) for c in s)


def possible(r):
    if r['FEATURECLA'].lower() in ('scientific station','historic place','meteorological station'):
        return None
    if not (5<=abs(r['LATITUDE'])<=64) or r['POP_MAX']<=0:
        return None
    terms=tuple(r['NAME_'+k] or '' for k in ('EN','DE','RU'))
    vals=[normalize(x) for x in terms]
    if not all(re.fullmatch(r'[а-я]{4,}' if i==2 else r'[a-z]{4,}',v) for i,v in enumerate(vals)):
        return None
    return set(vals)


def inflect(ru,morph):
    if ru.casefold().endswith(("и","о","е","у","э","ю")):
        return
    readings=morph.parse(ru)
    # Select a nominative or invariant reading, preferring a toponym.
    top=[p for p in readings if 'Geox' in p.tag and 'nomn' in p.tag]
    regular=[p for p in readings if 'NOUN' in p.tag and 'nomn' in p.tag]
    for parse in (top or regular)[:1]:
        for gram in ('gent','datv','accs','ablt','loct'):
            form=parse.inflect({gram})
            if form is not None:
                yield normalize(form.word)


def derive(raw):
    assert hashlib.sha256(raw).hexdigest()==DIGEST
    assert version('pymorphy3')=='2.0.6' and version('pymorphy3-dicts-ru')=='2.4.417150.4580142'
    import pymorphy3
    morph=pymorphy3.MorphAnalyzer()
    source=json.loads(raw)['features']
    usable=[]
    for feat in source:
        r=feat['properties']
        names=possible(r)
        if names:
            usable.append((r,names))
    frequency=Counter(word for _,names in usable for word in names)
    places=[r for r,names in usable if not names & STOP and all(frequency[x]==1 for x in names)]
    chosen=[]
    for h in (0,1):
        pool=sorted([p for p in places if int(p['LATITUDE']<0)==h],key=lambda p:(-p['POP_MAX'],p['NE_ID']))
        print(h,len(pool),flush=True)
        assert len(pool)>=sum(mode[h] for mode in SIZES)
        chosen.append(pool)
    entries=[]
    for mode,(north,south) in enumerate(SIZES):
        for h,size in enumerate((north,south)):
            start=sum(shape[h] for shape in SIZES[:mode])
            for r in chosen[h][start:start+size]:
                names=[r['NAME_'+k] for k in ('EN','DE','RU')]
                alt={normalize(r[k]) for k in ('NAME','NAMEASCII') if r[k]}
                alt.update(inflect(names[2],morph))
                entries.append(dict(id=r['NE_ID'],lat=r['LATITUDE'],pop=r['POP_MAX'],
                                    names=names,alt={v for v in alt if LETTERS.fullmatch(v) and v not in STOP}))
    official=set(normalize(w) for r in entries for w in r['names'])
    extra=Counter(v for r in entries for v in r['alt'])
    for r in entries:
        r['alt']=sorted(v for v in r['alt'] if v not in official and extra[v]==1)
    assert len(entries)==len(set(r['id'] for r in entries))
    print(len(source),len(usable),len(places),len(entries),len(official),sum(len(r['alt']) for r in entries))
    return entries


def main(raw,out):
    if not raw.exists():
        import requests
        response=requests.get(DATA,timeout=90)
        response.raise_for_status()
        assert hashlib.sha256(response.content).hexdigest()==DIGEST
        raw.write_bytes(response.content)
    entries=derive(raw.read_bytes())
    payload=('[\n'+',\n'.join(json.dumps(r,separators=(',',':'),ensure_ascii=False) for r in entries)+'\n]\n').encode()
    out.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest())


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
