"""Inspect the single-word robustness intervals of a public S33 or S36 experiment."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

from wassermark.prose_generate import vocabulary
from wassermark.word_tracks import TrackReader
from wassermark.word_track_race import TrackRace
from wassermark.word_track_profile import profile, KINDS, Site
from wassermark.wordcode import words
from .workload import HERE

TITLES = {"deletion": "Удаление", "substitution": "Замена", "insertion": "Вставка"}
STATUS = {"protected": "гарантия", "failure": "есть отказ", "unknown": "не установлено"}


def get_reader(tok, seed, mode="rim3"):
    key = np.random.default_rng([8, seed]).bytes(32)
    return TrackReader(TrackRace(tok, key), mode=mode, scale=3)


def load_answer(model, source, *, study="s33", arm="tracks"):
    folder = {"s33": HERE, "ru": HERE.parent / "word_boundary",
              "en": HERE.parent / "word_boundary_en"}[study]
    rows = json.loads((folder / "answers.json").read_bytes())
    match, = (r for r in rows if (r["model"], r["source"], r["arm"])
              == (model, source, arm))
    return match["text"], match["key"]


def report(result, seq, alpha, show_all, critical):
    lo, hi = result.interval()
    state = STATUS[Site(-1, lo, hi).state(alpha)]
    print(f"Слов {len(seq)}, p до правки {result.clean:.7g}, порог {alpha:.6g}")
    print(f"Любая одна правка — {state}. Максимальное p лежит в [{lo:.7g}, {hi:.7g}].")
    print("Индексы считаем с нуля после нормализации. Вставка — перед словом.")
    for kind in KINDS:
        sites = getattr(result, kind)
        groups = [sum(s.state(alpha) == status for s in sites) for status in STATUS]
        print(f"{TITLES[kind]} — " + ", ".join(
            f"{name} {n}" for name, n in zip(STATUS.values(), groups, strict=True)))
        if not (show_all or critical):
            sites = sorted(sites, key=lambda x: -x.upper)[:1]
        for site in sites:
            state = site.state(alpha)
            if show_all or state != "protected":
                token = seq[site.index] if site.index < len(seq) else "(конец)"
                print(f"  {site.index:3} {token[:28]:28} "
                      f"[{site.lower:.7g}, {site.upper:.7g}] {STATUS[state]}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Сертификат S33 или S36 для одной правки слова")
    parser.add_argument("tokenizer", type=Path, help="Закреплённый tokenizer.json Qwen3-0.6B")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", help="Файл UTF-8 или - для stdin")
    src.add_argument("--s33", nargs=2, metavar=("MODEL", "SOURCE"),
                     help="Публичный ответ S33-G, ar/fast и индекс 0…11")
    src.add_argument("--s36", nargs=3, metavar=("LANG", "MODEL", "SOURCE"),
                     help="S36 на русском (ru ar), S36-EN (en ar или en fast), индекс 0…11")
    parser.add_argument("--plain", action="store_true",
                        help="Для --s36 показать непомеченный контроль по тому же вопросу")
    parser.add_argument("--seed", type=int, help="Публичный номер опыта, обязателен для --file")
    parser.add_argument("--mode", choices=("rim1", "rim3"),
                        help="Заранее выберите одно правило чтения, для --s36 по умолчанию rim1, иначе rim3")
    parser.add_argument("--alpha", type=float, default=.01, help="Порог, по умолчанию 0.01")
    parser.add_argument("--verify", action="store_true", help="Повторно проверять примеры")
    parser.add_argument("--critical", action="store_true", help="Все незащищённые и неразрешённые места")
    parser.add_argument("--all", action="store_true", help="Показать и защищённые позиции")
    parser.add_argument("--json", action="store_true", help="Значения без текста, все позиции")
    parser.add_argument("--replace", nargs=2, metavar=("INDEX", "WORD"),
                        help="Отдельно показать результат после замены одного слова")
    args = parser.parse_args(argv)
    if not 0 < args.alpha < 1:
        parser.error("Нужен уровень от 0 до 1 без границ")
    if args.plain and not args.s36:
        parser.error("--plain применяется только к --s36")
    args.mode = args.mode or ("rim1" if args.s36 else "rim3")
    if args.s36 or args.s33:
        study, model, source = args.s36 or ("s33", *args.s33)
        if args.s36 and (study not in ("ru", "en") or (study == "ru" and model != "ar")):
            parser.error("Допустимы ru ar, en ar или en fast")
        if model not in ("ar", "fast") or source not in {str(i) for i in range(12)}:
            parser.error("Укажите ar или fast и номер вопроса от 0 до 11")
        if args.seed is not None:
            parser.error("В записи уже определён номер опыта")
        text, seed = load_answer(model, int(source), study=study,
                                 arm="plain" if args.plain else "tracks")
    else:
        if args.seed is None or args.seed < 0:
            parser.error("Для --file укажите неотрицательный --seed")
        text = sys.stdin.read() if args.file == "-" else Path(args.file).read_text(encoding="utf-8")
        seed = args.seed

    seq = words(text)
    if args.replace:
        pos, word = args.replace
        if not pos.isdecimal() or int(pos) >= len(seq) or len(words(word)) != 1:
            parser.error("Нужны индекс существующего слова от нуля и одно слово")
        idx = int(pos)
        new, = words(word)
        if new == seq[idx]:
            parser.error("После нормализации слово совпадает с исходным")
    reader = get_reader(vocabulary(args.tokenizer), seed, args.mode)
    p = profile(reader, text, verify=args.verify)
    data = {"seed": seed, "mode": args.mode, "alpha": args.alpha, "profile": asdict(p),
            "lower": p.lower, "upper": p.upper}
    if not args.json:
        print(f"Режим {args.mode}. Публичный номер {seed} служит только для воспроизведения опыта.")
        if args.s33 or args.s36:
            print(text, "\n")
        report(p, seq, args.alpha, args.all, args.critical)
    if args.replace:
        changed = seq.copy()
        changed[idx] = new
        value = reader.detect(" ".join(changed))
        if value > p.substitution[idx].upper:
            raise ArithmeticError("Нарушена верхняя оценка")
        data["changed"] = dict(index=idx, p=value, detected=value <= args.alpha)
        if not args.json:
            status = "метка обнаружена" if value <= args.alpha else "порог не пройден"
            print(f"Слово {idx}, «{seq[idx]}» → «{new}». "
                  f"Исходное p {p.clean:.7g}, новое p {value:.7g}, {status}.")
    if args.json:
        print(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main()
