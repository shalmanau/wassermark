"""Render the complete comparisons from the machine-readable S213 summaries."""

from pathlib import Path
import json

FOLDER = Path(__file__).parent


def decimal(value, places=2):
    if value is None:
        return "—"
    return f"{value:.{places}f}".replace(".", ",")


def render(folder=FOLDER / "results"):
    lines = [
        "# Все сопоставления S213",
        "",
        "В каждой строке 80 исходников. Три длины одного документа зависимы.",
        "В колонке «Передано» совпадают три отдельных счётчика точного чтения",
        "после записи, после потери группы и после перестановки с потерей.",
        "Замена и удаление относятся к одному слову. Отмена убирает одну правку",
        "отправителя. «Ошибочные» даёт число чужих сообщений после этих трёх",
        "воздействий в том же порядке. Остальные неуспехи — отказы. Уровень 2",
        "считается по выбору автора. Цена и правки — медианы среди выданных.",
        "«Фон» даёт число исходников, на которых читатель нашёл сообщение до записи.",
        "",
        "Для парных сравнений с S205 + и − означают приобретённые и потерянные",
        "передачи. Δ цены — медиана разности только для общих успехов, p —",
        "двусторонний точный тест Мак-Немара. Основное сравнение одно, P10",
        "на 1000 словах в S211. Только у P9 вдвое выше модельный допуск.",
        "",
        "В последней таблице ранг и достижимость относятся к первой глубине.",
        "«Вне» означает, что заданное сообщение недостижимо даже в линейной",
        "оболочке. «Бит» — подмножество этих случаев, запрещённое неизменностью",
        "младшего бита метки. Пустой банк считается отдельно. «Ни одного» и",
        "«Все» дают число статей с верхней оценкой 0 и 65 536 сообщений.",
        "Последний столбец — средняя верхняя оценка охватываемой доли",
        "сообщений по [методу линейной оболочки](EXTRA.md).",
    ]
    for split, title in (("dev", "Разработка"), ("s211", "Вторая половина S211")):
        result = json.loads((folder / f"{split}.json").read_text())
        span = json.loads((folder / f"{split}-span.json").read_text())
        delivery, paired, ranks = [], [], []
        for n, items in result.items():
            for name, item in items.items():
                ev = item["outcomes"]
                ok = [ev[k].get("ok", 0) for k in ("clean", "word", "drop", "undo")]
                assert ok[0] == ev["group"].get("ok", 0) == ev["mix"].get("ok", 0)
                bad = "/".join(str(ev[k].get("wrong", 0)) for k in ("word", "drop", "undo"))
                delivery.append((
                    n, name, *ok, bad, item["level2"], decimal(item["cost"]),
                    decimal(item["edits"], 1), item["raw_accept"],
                ))
                rel = item["vs_S205"]
                if name != "S205":
                    paired.append((
                        n, name, rel["gains"], rel["losses"], rel["resolved_parity"],
                        rel["both"], decimal(rel["median_cost_change"]),
                        decimal(rel["exact_p"], 4),
                    ))
                upper = span[n][name]
                ranks.append((
                    n, name, item["full_rank"], item["outside"], item["blocked"],
                    item["missing_geometry"], upper["zero"], upper["full"],
                    decimal(100 * upper["fraction"]) + "%",
                ))
        lines += ["", f"## {title}"]
        for title, head, rows in (
            (
                "Доставка и стоимость",
                "Слов|Схема|Передано|Замена|Удаление|Отмена|Ошибочные|Ур. 2|Цена|Правок|Фон",
                delivery,
            ),
            (
                "В сравнении с S205",
                "Слов|Схема|+|−|В том числе снят запрет S205|Оба|Δ цены|p",
                paired,
            ),
            (
                "Достижимость в линейной оболочке",
                "Слов|Схема|Полный ранг|Вне|Бит|Пустой банк|Ни одного|Все|Доля ≤",
                ranks,
            ),
        ):
            lines += ["", f"### {title}", "", "|" + head + "|"]
            lines.append("|---:|---|" + "---:|" * (len(rows[0]) - 2))
            lines.extend("|" + "|".join(map(str, row)) + "|" for row in rows)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    (FOLDER / "TABLES.md").write_text(render())
