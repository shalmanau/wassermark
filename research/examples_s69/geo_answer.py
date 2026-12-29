"""Bilingual postcard exercise. The input parser has no access to the exercise."""

import csv
from pathlib import Path
import unicodedata

from .answer import WORDS
from .typed import legal,orbit


with Path(__file__).with_name("countries.csv").open(encoding="utf-8") as file:
    TABLE = list(csv.DictReader(file))
LABELS = {lang:{2*i+side:row[role+"_"+lang]
                for i,row in enumerate(TABLE)
                for side,role in ((1,"country"),(2,"capital"))}
          for lang in ("ru","en")}


def normalize(word):
    word=word.casefold().replace("ё","е")
    # Keep Russian й. Accent marks stripped only on Latin words.
    if any("a"<=x<="z" for x in word):
        word="".join(x for x in unicodedata.normalize("NFD",word)
                     if not unicodedata.combining(x))
    return word


def forms(word):
    """Finite school vocabulary and standard Russian case endings."""
    w=normalize(word)
    yield w
    if w in ("филиппины","афины"):
        stem,ends=w[:-1],("","ам","ами","ах")
    elif w.endswith("ия"):
        stem,ends=w[:-1],("и","ю","ей","ею")
    elif w in ("гвинея",):
        stem,ends=w[:-1],("и","е","ю","ей","ею")
    elif w=="бразилиа":
        return
    elif w.endswith("а"):
        suff="и" if w[-2] in "шщчжкгх" else "ы"
        alt=("ей","ею") if w[-2] in "шщчж" else ("ой","ою")
        stem,ends=w[:-1],(suff,"е","у",*alt)
    elif w.endswith(("о","е","и","у")):
        return
    elif w.endswith(("й","ь")):
        stem,ends=w[:-1],("я","ю","е","ем")
    else:
        stem,ends=w,("а","у","е","ем" if w.endswith("ш") else "ом")
    for ending in ends:
        yield stem+ending


def aliases():
    # Bound to a single word per ID, with no change after seeing results.
    variants = {"Turkey":("Türkiye",), "Kyiv":("Kiev",),
                "Myanmar":("Burma",), "Мьянма":("Бирма",)}
    keys={}
    for lang in LABELS:
        for i,name in LABELS[lang].items():
            for initial in (name,*variants.get(name,())):
                options=forms(initial) if lang=="ru" else [normalize(initial)]
                for word in options:
                    if not WORDS.fullmatch(word) or keys.setdefault(word,i)!=i:
                        raise ValueError(f"colliding or invalid name {word}")
    return keys


KEYS=aliases()


def tokens(text):
    return [normalize(w) for w in WORDS.findall(unicodedata.normalize("NFC",text))]


def extract(text):
    return frozenset(KEYS[t] for t in tokens(text) if t in KEYS)


QUESTIONS={
    "ru":("Ученик путает столицу со страной. Как объяснить разницу на настоящем "
          "примере и правильно заполнить на открытке поля «Город» и «Страна»? "
          "Предложи две задачи для самопроверки и объясни ответы."),
    "en":("A student keeps mixing up a country and its capital. Can you use a real "
          "example to explain the difference and how to fill in the city and "
          "country fields on a postcard? Give two practice problems with solutions."),
}


def genitive(country):
    if country=="Филиппины":
        return "Филиппин"
    if country.endswith(("ия","ея")):
        return country[:-1]+"и"
    if country.endswith("а"):
        return country[:-1]+("и" if country[-2] in "шщчжкгх" else "ы")
    if country.endswith(("е","о","и","у")) or country=="Бангладеш":
        return country
    return country+"а"


def render(values,lang):
    values=frozenset(values)
    if len(values) not in (6,8) or orbit(values)!=legal(len(values)):
        raise ValueError("one full pair and equal roles required")
    x=next(v for v in values if v%2==1 and v+1 in values)
    labels=LABELS[lang]
    home,city=labels[x],labels[x+1]
    a,*n1,b=(labels[v] for v in sorted(values) if v%2 and v!=x)
    c,*n2,d=(labels[v] for v in sorted(values) if not v%2 and v!=x+1)
    if lang=="ru":
        pieces=[
            "Страна в адресе — это государство. Столица — город, в котором "
            "обычно работает правительство. "
            f"Представь, что открытку надо отправить в столицу "
            f"{genitive(home)}. В поле «Город» впишем «{city}», а в поле «Страна» — "
            f"«{home}». Даже если город всем известен, он не заменяет в адресе страну."
        ]
        if n1:
            pieces.append(
                f"Есть и другая ловушка. Можно ли написать «{n2[0]}» в строке города, "
                f"а ниже указать страну «{n1[0]}»? Нет. Поля выбраны верно, "
                "но на карте видно, что этот город находится в другой стране.")
        pieces.extend([
            f"Попробуй проверить две чужие открытки. В поле «Страна» на одной написано "
            f"«{a}», а на другой — «{d}». Какую запись нужно перенести в поле города? "
            f"Вторую, потому что «{d}» — название столицы.",
            f"Теперь на двух новых открытках сравни записи в поле «Город». "
            f"На первой стоит «{b}», на второй — «{c}». Где ошибка? "
            f"На первой. Слово «{b}» обозначает страну. На второй город указан "
            "правильно, осталось проверить, в какой он стране.",
        ])
    elif lang=="en":
        article="the " if home=="Philippines" else ""
        pieces=[
            "A country is a political unit. Its capital is a city, usually where "
            "the national government works. "
            f"Suppose you want to send a postcard to the capital of {article}{home}. "
            f"Write “{city}” in the city field and “{home}” in the country field. "
            "Even a famous capital doesn't take the place of the country in an address."
        ]
        if n1:
            pieces.append(
                f"There's another trap. Could you put “{n2[0]}” in the city field "
                f"and “{n1[0]}” in the country field? No. You've used the right "
                "fields, but a map will show you that this city is in a different country.")
        pieces.extend([
            f"Try checking two postcards. The first has “{a}” in the country field "
            f"and the second has “{d}”. Which entry belongs in the city field instead? "
            f"The second one, because “{d}” is the name of a capital.",
            f"Now compare the city fields on two more postcards. The first says "
            f"“{b}” and the second says “{c}”. Which one needs fixing? "
            f"The first one. “{b}” is a country. The second names a city, "
            "so all you need to do now is check which country it's in.",
        ])
    else:
        raise ValueError("unknown language")
    return " ".join(pieces)
