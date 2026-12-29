"""S30d. Three bilingual realizations. No receiver-side additions."""
from __future__ import annotations

from wassermark import grammar_verb as gv

# Dative via make_terms.parse/form, checked against the unchanged shared aliases.
DATIVE=tuple("""
театру кинотеатру музею галерее сцене студии библиотеке школе колледжу
университету академии лаборатории магазину офису банку фабрике складу
рынку пекарне кафе ресторану столовой отелю хостелу вокзалу аэропорту
платформе порту причалу гавани мосту туннелю перекрёстку автобусу
трамваю поезду кораблю больнице клинике аптеке церкви дворцу башне
памятнику фонтану площади парку саду площадке стадиону спортзалу бассейну
пляжу озеру реке пруду водопаду лесу ферме сараю маяку забору воротам
входу выходу скамейке лестнице
""".split())
WEAK_TIME=set("reception discussion inspection visit appointment operation rescue reunion filming audition".split())
WEAK_PROPERTY=set("bright pale ordinary rare strange elegant lightweight unusual beautiful".split())
USED=set("dirty wet damp torn crumpled broken cracked rusty".split())


def merit(row):
    score=gv.ge.merit(row[:6])
    if score is None:
        return None
    e,_,_,c,_,_=gv.ge.concepts(row[:6])
    return (score-18*(e["en"] in WEAK_TIME)-12*(c["en"] in WEAK_PROPERTY)
            -18*(c["en"] in USED and gv.ACTIONS[row[-1]][0]=="bought")+5*(row[3]<16))


def best(options):
    scored=((merit(r),-j,r) for j,r in enumerate(options))
    return max((t for t in scored if t[0] is not None),default=(None,None,None))[2]


def kind(row,style):
    if style not in (0,1,2):
        raise ValueError("Choose time, subject or place first")
    verb=gv.ACTIONS[row[-1]][0]
    if verb=="held":
        return 2
    if verb in ("carried","brought") and style==2:
        return 1
    return style


def render(row,lang,style):
    e,s,a,c,o,l=gv.ge.concepts(row[:6])
    action=gv.ACTIONS[row[-1]]
    verb=action[0]
    form=kind(row,style)
    if lang=="en":
        time="after "+("" if e["en"] in gv.ge._BARE else "the ")+e["en"]
        who=gv.ge._article(s["en"],a["en"])
        item=gv.ge._article(c["en"],o["en"])
        phrase=f"{who} {verb} {item}"+(" in one hand" if verb=="held" else "")
        prep={"carried":"past","brought":"to"}.get(verb,"near")
        place=f'{prep} the {l["en"]}'
        sentence=(f"{time}, {phrase} {place}",f"{phrase} {place} {time}",
                  f"{place}, {phrase} {time}")[form]
    elif lang=="ru":
        time=f'после {e["form"]}'
        who=f'{s["forms"][a["g"]]} {a["form"]}'
        item=f'{c["forms"][o["g"]]} {o["form"]}'
        v=action[a["g"]+1]+(" в руке" if verb=="held" else "")
        if verb=="brought":
            # к входу, ко входу are both attested, prefer ко before вх.
            dest=DATIVE[row[5]]
            place=("ко " if dest.startswith("вх") else "к ")+dest
        else:
            place=("мимо " if verb=="carried" else "возле ")+l["form"]
        sentence=(f"{time} {who} {v} {item} {place}",f"{who} {time} {v} {item} {place}",
                  f"{place} {time} {who} {v} {item}")[form]
    else:
        raise ValueError("Choose en or ru")
    return sentence[0].upper()+sentence[1:]+"."
