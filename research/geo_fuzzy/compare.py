"""Public offline demonstration. Never choose between versions by detection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from wassermark import cities as c,balanced_cities as b
from .exact import ExactReader


HERE=Path(__file__).parent


def samples(bits,value,lang,seeds=(634001,634003,634007)):
    table=json.loads((HERE/"balanced.json").read_bytes())[str(bits)]
    exact=json.loads((HERE/"exact.json").read_bytes())["analytic"][str(bits)]["stat"]
    vocab=c.vocabulary()[0]
    index=c.LANGS.index(lang)
    for (name,cls,data),seed in zip((("S29",c.CityReader,table["s29"]),
                                    ("F4",b.BalancedReader,table["balanced"]),
                                    ("F4+",ExactReader,exact)),seeds,strict=True):
        reader=cls(c.CityKey.demo(seed))
        ids=reader.encode(bits,value)
        text=reader.write(bits,value,lang=lang)
        offset=c.OFFSETS[bits//8]
        n,s,*_=c.TABLES[bits//8]
        south=next(i for i in range(offset+n,offset+n+s) if i not in ids)
        old,new=(vocab[x]["names"][index] for x in (ids[0],south))
        # Word boundaries are essential if the old name is part of another word.
        token=next(t for t in c.TOKENS.finditer(text) if t.group()==old)
        changed=text[:token.start()]+new+text[token.end():]
        for body in (text,changed):
            z=reader.detect(body)
            assert z.detected and (z.bits,z.value)==(bits,value)
        assert c.extract(changed)==set(ids[1:])|{south}
        yield name,seed,text,old,new,z,data["same_mode"]["p"]


def run(bits,value,lang):
    print("Три отдельные демонстрации на открытых ключах. Заранее выбран один читатель на текст.")
    print("Читатель восстанавливает номер. Фактическая ошибка в изменённом предложении останется.")
    for name,seed,text,old,new,z,p in samples(bits,value,lang):
        print(f"\n{name}, публичное семя {seed}\n{text}")
        print(f"Проверочная замена северного названия на южное — {old} → {new}.")
        print(f"До и после получено {z.bits} бит, номер {z.value}." if bits else
              "До и после обнаружен признак без номера.")
        print(f"Цена случайного срабатывания при таком составе имён у независимого текста ≤ {100*z.p:.7f}%.")
        print(f"Худший риск чужого номера своей ширины для одной внешней редакции — {100*p:.7f}%.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bits",type=int,choices=(0,8,16),default=16)
    p.add_argument("--value",type=int)
    p.add_argument("--lang",choices=c.LANGS,default="ru")
    a=p.parse_args()
    if a.value is None:
        a.value={0:None,8:137,16:2026}[a.bits]
    if (a.bits==0 and a.value is not None) or (a.bits and not 0<=a.value<2**a.bits):
        p.error("Set an unsigned integer of the requested width, or omit --value for zero bits")
    run(**vars(a))
