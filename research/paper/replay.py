"""Live, portable demonstrations for the Russian report. No files, keys or models to download."""
from __future__ import annotations

import json
from wassermark.exercise_reader import CompleteExerciseReader, ExerciseKey

EXAMPLE = "После бури рассеянный фермер нёс лёгкую коробку мимо площадки."
SEED = 2039


def messages():
    """Example texts and expectations for verification, never passed jointly to a reader."""
    author = CompleteExerciseReader(None, ExerciseKey.demo(SEED))
    for label, raw in (("Только метка", None), ("Ноль в одном байте", b"\0"),
                       ("Ноль в двух байтах", b"\0\0"), ("Слово «парк»", "парк".encode())):
        txt = author.events.write(raw, lang="ru")
        yield label, txt, raw
        if raw and len(raw) == 8:
            # Leave both sentences explaining the assignment and its opening intact.
            parts = txt.split(". ")
            assert len(parts) == 11 and txt.count("Сергей") == 1
            mixed = ". ".join(parts[:1] + parts[1:-2][::-1] + parts[-2:])
            yield "Обратный порядок заказов и новое имя", mixed.replace("Сергей", "Другой"), raw
    for label, txt in (("Учебная фраза", EXAMPLE),
                       ("Замена на антоним и повторный набор",
                        "после бури рассеянный фермер нес тяжелую коробку мимо площадки"),
                       ("Пропущены оба прилагательных", "После бури фермер нёс коробку мимо площадки.")):
        yield label, txt, (2026).to_bytes(2, "big")


def check():
    """Construct the reader from scratch before generating any teaching examples."""
    reader = CompleteExerciseReader(None, ExerciseKey.demo(SEED))
    for label, text, expected in messages():
        verdict = reader.detect(text, alpha=.001)
        if not verdict.detected or verdict.p > .001:
            raise RuntimeError(f"Undetected example: {label}")
        got = None if verdict.bits == 0 else verdict.value.to_bytes(verdict.bits//8, "big")
        if got != expected or verdict.bits != 8*len(expected or b""):
            raise RuntimeError(f"Wrong length or payload: {label}")
        if got is None:
            value = "без сообщения"
        elif verdict.bits == 64:
            value = got.decode()
        else:
            value = verdict.value
        yield dict(example=label, text=text, bits=verdict.bits, value=value,
                   hex=got.hex() if got is not None else None, p=verdict.p)


def main():
    print("Открытый учебный ключ 2039. Все заказы вымышлены. Уровень 0,1%.")
    for i, record in enumerate(check(), 1):
        print(f"\n{i}. {record['example']}\n{record['text']}")
        print(json.dumps({k: v for k, v in record.items() if k not in ("example", "text")},
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
