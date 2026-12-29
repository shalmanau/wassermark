"""Four paired topics. English/Russian summaries written for the experiment."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from research.live_trial_s55.workload import SYS, KEYS

HERE=Path(__file__).parent
ITEMS=(
    ("https://www.nasa.gov/centers-and-facilities/langley/katherine-johnson-biography/",
     "What did Katherine Johnson do for Alan Shepard's flight and for John Glenn's flight? Why did Glenn request her help?",
     "Katherine Johnson was a mathematician. She analysed the trajectory for Alan Shepard's Freedom 7 mission in May 1961. For John Glenn's orbital flight on Friendship 7 in 1962, electronic computers had calculated the trajectory. The astronauts were concerned about computer failures. Glenn wanted an independent check before launch. Johnson checked the same inputs and equations using a mechanical calculator.",
     "Чем Кэтрин Джонсон помогла при подготовке полётов Алана Шепарда и Джона Гленна? Зачем Гленн попросил её о помощи?",
     "Математик Кэтрин Джонсон анализировала траекторию полёта Алана Шепарда на корабле «Фридом-7» в мае 1961 года. В 1962 году электронные компьютеры рассчитали траекторию орбитального полёта Джона Гленна на корабле «Френдшип-7». Астронавты опасались сбоев вычислительной техники. Перед стартом Гленн попросил о независимой проверке. Джонсон проверила расчёты на механической счётной машине с теми же исходными данными и уравнениями."),
    ("https://spaceplace.nasa.gov/seasons/en/",
     "If Earth is close to the Sun in January, why is it winter in the north and summer in the south?",
     "Earth's orbit is not perfectly circular. Earth is nearest to the Sun in early January. The rotation axis is tilted and keeps almost the same direction as Earth orbits the Sun. Near December the South Pole tilts toward the Sun. Sunlight reaches the Southern Hemisphere more directly and the Northern Hemisphere less directly. The pattern reverses about six months later.",
     "Если в январе Земля близка к Солнцу, почему на севере зима, а на юге лето?",
     "Орбита Земли немного отличается от окружности. В начале января Земля ближе всего к Солнцу. Ось вращения Земли наклонена и во время движения по орбите сохраняет почти одно и то же направление. В декабре к Солнцу наклонён Южный полюс. В Южном полушарии солнечные лучи падают более отвесно, в Северном более полого. Примерно через полгода картина меняется на противоположную."),
    ("https://www.nasa.gov/people/dorothy-vaughan/",
     "How did Dorothy Vaughan's work change as electronic computers came into use? Explain her roles before and after the change.",
     "Dorothy Vaughan was a mathematician at Langley. In 1949 she became the head of West Computing, a group of women who performed calculations for engineers. She was the first Black supervisor at NACA. When NACA became NASA in 1958, the segregated office was closed. Vaughan joined the new Analysis and Computation Division, became an expert in FORTRAN programming and contributed to the Scout launch vehicle programme.",
     "Как изменилась работа Дороти Вон с появлением электронных компьютеров? Расскажите, чем она занималась до и после этого перехода.",
     "Математик Дороти Вон работала в центре Лэнгли. В 1949 году она возглавила West Computing, группу женщин, которые выполняли расчёты для инженеров. Вон стала первым чернокожим руководителем в NACA. В 1958 году, когда на смену NACA пришло NASA, подразделение с расовой сегрегацией закрыли. Вон перешла в новый отдел анализа и вычислений, освоила программирование на языке Фортран на высоком уровне и участвовала в программе ракеты-носителя «Скаут»."),
    ("https://science.nasa.gov/eclipses/types/",
     "Why does the Sun sometimes look like a bright ring during an eclipse, while at other times its entire disk is hidden? Where would the full eclipse be visible?",
     "A solar eclipse occurs when the Moon moves between the Sun and Earth. At or near its greatest distance from Earth, the Moon can look smaller than the Sun. When their centres line up for an observer, the Moon can then cover the centre of the Sun but leave a bright ring. During a total eclipse the Moon hides the entire solar disk for people in the central part of its shadow on Earth. A different location can see only a partial eclipse.",
     "Почему при одних затмениях Солнце видно в виде яркого кольца, а при других его диск скрыт целиком? Откуда можно увидеть полное затмение?",
     "При солнечном затмении Луна проходит между Землёй и Солнцем. Вблизи самой далёкой от Земли точки орбиты Луна может выглядеть меньше Солнца. Тогда при совпадении видимых центров дисков для наблюдателя она закрывает середину Солнца и оставляет яркое кольцо. При полном затмении Луна закрывает весь солнечный диск для людей в центральной части лунной тени на Земле. В другом месте затмение может быть лишь частным."),
)
ARMS={"gate":("plain","pivot"),"compare":("tracks","clockmark","kgw")}


def jobs(stage):
    for lang in ("en","ru"):
        offset = 1 if lang=="en" else 3
        for i,item in enumerate(ITEMS):
            prompt,ref = item[offset:offset+2]
            label = "Notes. " if lang=="en" else "Справка. "
            options = [(mode,arm) for mode in ("question","notes") for arm in ARMS[stage]]
            for j in np.random.default_rng([660241,i]).permutation(len(options)):
                mode,arm=options[j]
                tag = f"{lang}-{i+1:02d}-{mode}"
                yield dict(id=i+1,source=tag,lang=lang,mode=mode,arm=arm,channel="plain",
                           prompt=prompt if mode=="question" else label+ref+"\n\n"+prompt,
                           system=SYS[lang],seed=660237+i,key=KEYS[lang][i%3])


if __name__=="__main__":
    for stage in ARMS:
        data = "".join(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n" for row in jobs(stage))
        (HERE/(stage+".jsonl")).write_text(data)
