"""An offline interoperability check, with no tuning, generation model or quality claims."""
from __future__ import annotations

import argparse
import json

from wassermark.exercise_reader import CompleteExerciseReader, ExerciseKey
from .replay import SEED


def edit(text, lang):
    """Retype and reverse the order records. Erase one person's name with an ordinary word."""
    parts = text.split(". ")
    if len(parts) < 5:
        raise ValueError("This example needs two or more canonical order sentences")
    orders = parts[1:-2][::-1]
    name, rest = orders[0].split(" ", 1)
    replacement = {"ru": "Клиент", "en": "Someone"}[lang]
    if name.casefold() == replacement.casefold():
        raise ValueError("No replacement was made")
    orders[0] = replacement + " " + rest
    modified = ". ".join([parts[0], *orders, *parts[-2:]])
    return " ".join(modified.lower().replace("ё", "е").split())


def verify():
    """The reader only receives the retold example and a decision level."""
    reader = CompleteExerciseReader(None, ExerciseKey.demo(SEED))
    writer = CompleteExerciseReader(None, ExerciseKey.demo(SEED)).events
    # Deliberately keep the numeric value fixed while the leading zero count changes.
    for size in range(9):
        message = (7).to_bytes(size, "big") if size else None
        for lang in ("ru", "en"):
            original = writer.write(message, lang=lang)
            changed = edit(original, lang)
            result = reader.detect(changed, alpha=.001)
            if not result.detected or result.p > .001 or result.bits != 8 * size:
                raise RuntimeError(f"Presence or length mismatch at {size} bytes, {lang}")
            raw = result.value.to_bytes(result.bits // 8, "big") if result.bits else None
            if raw != message:
                raise RuntimeError(f"Payload mismatch at {size} bytes, {lang}")
            yield {"language": lang, "bits": result.bits, "hex": raw.hex() if raw else None,
                   "p": result.p, "original": original, "edited": changed}


def main():
    parser = argparse.ArgumentParser(description="Сравнить передачу 0–8 байтов в двух языках")
    parser.add_argument("--json", action="store_true", help="Показать оба текста каждой проверки")
    args = parser.parse_args()
    if args.json:
        print(json.dumps(list(verify()), ensure_ascii=False, indent=2, allow_nan=False))
        return
    print("Один учебный ключ 2039. Все заказы в обратном порядке, одно имя заменено.")
    for row in verify():
        payload = row["hex"] if row["bits"] else "только метка"
        print(f"{row['language']}  {row['bits']:2} бит  {payload:16}  p={row['p']:.6g}")


if __name__ == "__main__":
    main()
