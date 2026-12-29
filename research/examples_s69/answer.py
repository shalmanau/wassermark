"""Independent RU/EN school explanation and unordered, names-only reader."""

import csv
from pathlib import Path
import re
import unicodedata


with Path(__file__).with_name("names.csv").open(encoding="utf-8") as file:
    TABLE = {int(row["num"]):row for row in csv.DictReader(file)}
EN = {z: row["en"] for z,row in TABLE.items()}
RU = {z: row["ru"] for z,row in TABLE.items()}
# Common Russian spelling of iodine in school texts.
RU[53] = "йод"
WORDS = re.compile(r"[^\W_]+")


def cases(word):
    if word.endswith("ий"):
        stem, endings = word[:-2], ("ия", "ию", "ием", "ии")
    elif word in ("медь", "ртуть"):
        stem, endings = word[:-1], ("и", "ью")
    elif word == "никель":
        stem, endings = word[:-1], ("я", "ю", "ем", "е")
    elif word.endswith("а"):
        stem, endings = word[:-1], ("ы", "е", "у", "ой", "ою")
    elif word.endswith("о"):
        stem, endings = word[:-1], ("а", "у", "ом", "е")
    else:
        stem = {"свинец":"свинц", "марганец":"марганц"}.get(word,word)
        endings = ("а", "у", "ом", "е")
    return (word,) + tuple(stem+suffix for suffix in endings)


GEN = {z:cases(word)[1] for z,word in RU.items()}


def aliases():
    english = {13: ("aluminum",), 16: ("sulphur",), 55: ("cesium",), 74: ("wolfram",)}
    keys = {}
    for z,row in TABLE.items():
        words = [EN[z], *english.get(z,()), *cases(RU[z]), *cases(row["ru"])]
        for word in words:
            if not WORDS.fullmatch(word) or keys.setdefault(word,z) != z:
                raise ValueError(f"colliding or invalid name {word}")
    return keys


KEYS = aliases()


def extract(text):
    text = unicodedata.normalize("NFC", text).casefold().replace("ё","е")
    return frozenset(KEYS[x] for x in WORDS.findall(text) if x in KEYS)


def electrons(n):
    suffix = "ов"
    if n%10 == 1 and n%100 != 11:
        suffix = ""
    if n%10 in (2,3,4) and n%100 not in (12,13,14):
        suffix = "а"
    return f"{n} электрон{suffix}"


def particles(n):
    return f"{n} electron" + ("s" if n != 1 else "")


QUESTIONS = {
    "ru": ("Можно ли определить элемент по числу электронов в атоме или одноатомном "
           "ионе? Объясни на примерах, как учитывать заряд и пользоваться "
           "периодической таблицей. Дай две задачи для самопроверки с ответами."),
    "en": ("Can you identify an element by counting the electrons in an atom or a "
           "monatomic ion? Use examples to explain how charge and the periodic "
           "table help. Give me two practice problems with answers."),
}


def render(values, lang):
    values = frozenset(values)
    pairs = [x for x in values if x % 2 == 1 and x+1 in values]
    if len(pairs) != 1 or len(values) not in (6,8):
        raise ValueError("answer requires one pair and four or six other names")
    lo = pairs[0]
    hi = lo+1
    # Prefer the two middle examples for neutral comparisons. The quiz is
    # always on different elements from the worked examples.
    c,a,*more,b,d = sorted(values - {lo,hi})
    if lang == "ru":
        pieces = [
            f"У нейтрального атома {GEN[lo]} {electrons(lo)}. "
            f"У нейтрального атома {GEN[hi]} на один электрон больше, "
            f"то есть {hi}. Если убрать один электрон, останется столько же, сколько "
            f"у {GEN[lo]}, но ядро не изменится.",
            f"Вот почему важно знать заряд. У каждого элемента своё число протонов "
            f"в ядре, то есть порядковый номер в таблице Менделеева. "
            f"У {GEN[a]} это {a}, у {GEN[b]} — {b}. Для нейтрального атома "
            f"эти числа дают и количество электронов. Для иона к числу "
            f"электронов надо прибавить заряд в единицах элементарного заряда "
            f"с учётом знака.",
        ]
        if more:
            x,y = more
            pieces.append(f"Проверим знак на двух ионах с зарядом +2. "
                          f"Ион {GEN[x]} имеет {electrons(x-2)}, "
                          f"а ион {GEN[y]} — {electrons(y-2)}. "
                          f"Прибавим по два и вернёмся к номерам {x} и {y}.")
        pieces.append(f"Попробуй теперь найти в таблице элемент, "
                      f"у которого нейтральный атом имеет {electrons(c)}. "
                      f"А какому элементу принадлежит ион с зарядом +1, "
                      f"если у него {electrons(d-1)}? "
                      f"В первом случае сразу получаем номер {c}. "
                      f"Во втором прибавляем единицу и получаем {d}. "
                      f"Ответы по порядку — {RU[c]} и {RU[d]}.")
    elif lang == "en":
        pieces = [
            f"A neutral atom of {EN[lo]} has {particles(lo)}. "
            f"Now start with a neutral atom of {EN[hi]}, which has {particles(hi)}. "
            f"Remove one electron and the count matches that of {EN[lo]}, "
            f"yet the nucleus hasn't changed.",
            f"That's why you need the charge. The number of protons in the "
            f"nucleus identifies the element. Look for its atomic number in "
            f"the periodic table. It's {a} for {EN[a]} and {b} for {EN[b]}. "
            f"These numbers also count the electrons in the neutral atoms. "
            f"For an ion, add its signed charge in elementary charge units "
            f"to its electron count to get the atomic number.",
        ]
        if more:
            x,y = more
            pieces.append(f"To check the sign, take two ions of charge +2. "
                          f"The ion of {EN[x]} has {particles(x-2)} and "
                          f"the ion of {EN[y]} has {particles(y-2)}. "
                          f"Adding two gives the atomic numbers {x} and {y} again.")
        pieces.append(f"Try using the table yourself. Which element has "
                      f"{particles(c)} in a neutral atom? Which element gives "
                      f"an ion with {particles(d-1)} and a charge of +1? "
                      f"The first atomic number is simply {c}. For the second, "
                      f"add one to get {d}. The answers are {EN[c]} and {EN[d]}, "
                      f"in that order.")
    else:
        raise ValueError("unsupported language")
    return " ".join(pieces)
