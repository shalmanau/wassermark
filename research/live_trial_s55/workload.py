"""One-to-one paired public diagnostic questions in two languages."""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np

from research.word_boundary.workload import KEYS as RU
from research.word_boundary_en.workload import KEYS as EN

HERE = Path(__file__).parent
KEYS = {"ru": RU, "en": EN}
SYS = {
    "ru": ("Ответь ясно и точно по-русски, одним связным абзацем. Сначала дай прямой ответ, "
           "затем обоснуй его. Цель для развёрнутого объяснения — пять-семь полезных предложений. "
           "Если ответ короче, не растягивай его. Не добавляй неподтверждённых подробностей. "
           "Если в вопросе есть справка, используй только сведения из неё."),
    "en": ("Answer clearly and accurately in one paragraph in English. Give the direct answer first "
           "and then explain why. For a full explanation aim for five to seven useful sentences. "
           "A shorter answer is fine. Do not pad it or add unsupported details. "
           "When notes are given, use the information in those notes only."),
}
# Matched suite, grouped in three blocks, each with a four-item gate.
QUESTIONS = (
    ("science", "Почему запаянный пакет чипсов может раздуться по дороге из долины на высокий горный перевал, даже если его температура почти не меняется?",
     "Why might a sealed bag of chips puff up on the way from a valley to a high mountain pass, even if its temperature hardly changes?"),
    ("notes", "Справка. Школьная библиотека закрывается на ремонт с 3 по 9 июня включительно. Срок возврата книг, выпадающий на эти дни, перенесли на 10 июня. Электронный каталог доступен всё время. Мне нужно вернуть книгу 5 июня. Что мне делать и чем я могу пользоваться во время ремонта?",
     "Notes. The school library is closed for repairs from June 3 through June 9 inclusive. All book returns due during the closure have been moved to June 10. The online catalog remains available throughout. My book is due June 5. What should I do and what can I still use during the repairs?"),
    ("biography", "Кто такая Ада Лавлейс и чем известна её работа с аналитической машиной Чарльза Бэббиджа?",
     "Who was Ada Lovelace and what was her work on Charles Babbage's Analytical Engine known for?"),
    ("math", "После скидки в 20 процентов настольная игра стоит 72 рубля. Как найти цену до скидки? Почему нельзя просто прибавить 20 процентов к 72?",
     "After a 20 percent discount a board game costs 72 dollars. How do you find the original price? Why can't you just add 20 percent to 72?"),
    ("science", "Будут ли обычные песочные часы отсчитывать время в свободно плавающей кабине орбитальной станции? Почему?",
     "Will an ordinary hourglass keep time as it floats freely inside an orbiting space station? Why?"),
    ("science", "Почему металлическую крышку стеклянной банки иногда легче открутить, если ненадолго полить саму крышку тёплой водой?",
     "Why can briefly running warm water over the metal lid of a glass jar sometimes make the lid easier to unscrew?"),
    ("science", "Почему в тумане в свете фонаря виден сам световой луч, если смотреть на него сбоку?",
     "Why can you see the beam of a flashlight from the side in fog?"),
    ("biography", "Кем была Розалинд Франклин и как её исследования помогли выяснить строение ДНК?",
     "Who was Rosalind Franklin and how did her research help reveal the structure of DNA?"),
    ("math", "Поезд прошёл 90 километров за полтора часа и ещё 60 километров за один час с четвертью. Как найти среднюю скорость за весь путь и почему простое среднее двух скоростей может подвести?",
     "A train travels 90 kilometres in an hour and a half, then 60 kilometres in an hour and a quarter. How do I find its average speed for the whole trip? Why might averaging the two speeds give a wrong answer?"),
    ("notes", "Справка. В двух классах было по 24 ученика. В первом 18 сдали задание в срок, во втором — 15. В первом учитель напомнил о сроке, группы не формировали случайно. Что можно сказать о разнице и можно ли точно приписать её напоминанию?",
     "Notes. Two classes each had 24 students. In the first class 18 handed in the assignment on time, compared with 15 in the second. The first teacher gave a reminder. Students were not assigned to classes at random. How big is the difference? Can we be sure the reminder caused it?"),
    ("notes", "Справка. Автобус до музея отправляется в 9 утра. Билеты продают с 8 часов 30 минут. Посадка закрывается за пять минут до отправления. На дорогу от кассы до автобуса нужно десять минут. Я получу билет в 8 часов 48 минут. Успею ли я к закрытию посадки?",
     "Notes. The museum bus leaves at 9 am. Tickets go on sale at 8:30 am. Boarding closes five minutes before departure. It takes ten minutes to walk from the ticket counter to the bus. If I get my ticket at 8:48 am, will I reach the bus before boarding closes?"),
    ("notes", "Справка. Датчик в теплице каждый час записывает температуру. В 12 часов он показал 24 градуса, в 14 часов — 28. Запись за 13 часов потеряна. Ученик утверждает, что тогда было ровно 26 градусов. Следует ли это из показаний и откуда он мог взять число 26?",
     "Notes. A greenhouse sensor records the temperature each hour. It read 24 degrees at noon and 28 at 2 pm. The 1 pm record was lost. A student says it was exactly 26 degrees at 1 pm. Does that follow from the readings, and how might the student have obtained 26?"),
)
ARMS = ("plain", "pivot", "tracks", "clockmark", "kgw")
STAGES = {"gate": (range(4), ARMS[:2]), "complete": (range(4, 12), ARMS[:2]),
          "compare": (range(12), ARMS[2:])}


def jobs(lang, stage):
    items, arms = STAGES[stage]
    for i in items:
        question = QUESTIONS[i]
        for arm in np.random.default_rng([655080, i]).permutation(arms).tolist():
            yield dict(id=i+1, lang=lang, arm=arm, key=KEYS[lang][i % 3],
                       seed=655081+i, prompt=question[1 if lang == "ru" else 2], system=SYS[lang])


def sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
