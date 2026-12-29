"""S73. Newly phrased bilingual questions and short reference notes for judges."""
from __future__ import annotations

import json
from pathlib import Path
from random import Random

from research.live_trial_s55.workload import KEYS, SYS

HERE=Path(__file__).parent
ARMS=("plain","pivot","split","tracks","clockmark","kgw")
# slug at https://spaceplace.nasa.gov/<slug>/en/, EN, RU, grading facts.
QUESTIONS=(
    ("blue-sky",
     "Why does a clear sky usually look blue, yet the setting Sun can look orange or red?",
     "Почему ясное небо обычно голубое, а Солнце на закате бывает оранжевым или красным?",
     "Air molecules scatter shorter visible wavelengths more strongly. We receive scattered blue light across the sky. At sunset a longer path removes more short wavelengths from the direct beam, leaving relatively more red and orange."),
    ("sun-heat",
     "How does the Sun keep producing so much energy? What makes the process possible deep inside it?",
     "Откуда у Солнца столько энергии? Благодаря каким условиям этот процесс идёт глубоко внутри Солнца?",
     "Gravity confines dense plasma at high temperature and pressure in the core. Nuclear fusion converts hydrogen into helium and releases energy. Chemical burning is not the source."),
    ("all-about-mars",
     "Why does Mars look red from space? What can its winds do to the dust on the surface?",
     "Почему Марс из космоса выглядит красным? Что марсианские ветры могут делать с пылью на поверхности?",
     "Iron oxides in surface material give a reddish colour. Winds lift and redistribute fine dust and can create dust storms, sometimes on a planetary scale. A particular oxidation history is not required."),
    ("all-about-venus",
     "Venus is farther from the Sun than Mercury. How can its surface still be hotter?",
     "Венера дальше от Солнца, чем Меркурий. Как получается, что у неё на поверхности жарче?",
     "Very thick atmosphere rich in CO2 strongly reduces net heat loss by thermal radiation. Mercury has almost no atmosphere. Venus is hottest even though it receives less sunlight per unit area above the atmosphere."),
    ("comets",
     "Why does a comet develop a tail near the Sun? Does the tail always point the way the comet has just come from?",
     "Почему рядом с Солнцем у кометы появляется хвост? Всегда ли он тянется туда, откуда только что прилетела комета?",
     "Heating turns ices into gas, releasing dust. Solar radiation and/or outflowing particles shape tails generally away from Sun, not necessarily behind the comet. Ion tail points nearly away, dust can curve."),
    ("gps",
     "How can a GPS receiver in a phone work out its position? What does it gain from hearing several satellites?",
     "Как приёмник GPS в телефоне определяет своё положение? Зачем ему сигналы сразу нескольких спутников?",
     "Receiver uses one-way satellite signals and known satellite positions to estimate distances from travel time and combine constraints. Four independent signals normally solve 3D position and receiver clock bias. No need to upload location to satellites."),
    ("asteroid-or-meteor",
     "Is a shooting star really a star? What do we call the flash and what do we call a fragment that reaches the ground?",
     "Действительно ли падающая звезда — это звезда? Как называют саму вспышку и как называют обломок, долетевший до земли?",
     "Small body enters the atmosphere. Luminous streak is a meteor, not a star. A surviving piece on the surface is a meteorite. Meteoroid denotes the incoming body."),
    ("all-about-saturn",
     "From a distance Saturn's rings can look like a solid disk. What are we actually seeing, and is Saturn the only planet with rings?",
     "Издалека кольца Сатурна могут казаться сплошным диском. Что мы видим на самом деле и только ли у Сатурна есть кольца?",
     "Many separate orbiting pieces, largely water ice plus rocky material or dust. Other giant planets have rings too. Examples are not required. Precise ages or counts are unnecessary."),
    ("all-about-mercury",
     "Mercury is so close to the Sun. Why can it get extremely cold there at night?",
     "Меркурий так близко к Солнцу. Почему же ночью там бывает очень холодно?",
     "Mercury lacks a substantial atmosphere to retain or redistribute heat. Once unlit, the surface radiates heat for a long night. A very thin exosphere is present. Saying almost no atmosphere is sufficient."),
)


def jobs():
    for lang in ("en","ru"):
        for i,item in enumerate(QUESTIONS,1):
            order=list(ARMS)
            Random(73000+i).shuffle(order)
            for arm in order:
                yield dict(id=i,lang=lang,source=f"{lang}-{i:02d}-question",key=KEYS[lang][(i-1)%3],
                           mode="question",arm=arm,channel="plain",seed=73100+i,
                           prompt=item[1 if lang=="en" else 2],system=SYS[lang])


def workload():
    return "".join(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n" for row in jobs())


if __name__=="__main__":
    (HERE/"questions.jsonl").write_text(workload())
