"""Loose pre-screen for S165. Publish counts only, never source text."""

from collections import Counter
import json
from pathlib import Path
import re
import sys

from wassermark.meaning_mentions import _protected
from wassermark.meaning_text import words

SOURCES = {"dev": "v6", "wiki-extra": "wiki-b", "gazeta": "news-b"}
PATTERNS = {
    "multiplier": r"(?:тысяч[а-яё]*|миллион[а-яё]*|миллиард[а-яё]*|триллион[а-яё]*|млн|млрд|трлн|тыс)",
    "named_units": r"(?:доллар[а-яё]*|евро|рубл[а-яё]*|процент(?:а|ов|ы|ам|ах)?)",
    "direct_count": r"[1-9]\d? [а-яё]{3,}",
    "round": r"(?:[3-9]0|[1-9]00|[1-9]0*000) [а-яё]{3,}",
    "spots": r"(?:[1-9]\d?|дв[ае]|три|четыре|пять|шесть|семь|восемь|девять|десять) (?:лет|год[а]?|час[а-яё]*|минут[а-яё]*|дней|дн[яе][йя]?|месяц[а-яё]*|недел[а-яё]*)",
    "singular_duration": r"(?:(?:через|спустя|за|на) (?:год|полгода|месяц|неделю|день|час|минуту)|(?:год|полгода|месяц|неделю|день|час|минуту) спустя)",
    "age": r"в (?:возрасте |возрасте до )?\d{1,2} (?:лет|года?|году)",
    "duration": r"(?:в течение|на протяжении|вплоть до|в период|в периоде|начиная с)",
    "decade": r"(?:\d{2,4}-(?:е|х|ые|ых) год[а-яё]*)",
    "freq": r"(?:ежедневно|ежегодно|еженедельно|ежемесячно|каждый (?:год|месяц|день)|каждую неделю)",
    "scale": r"(?:в \d раза|вдвое|втрое|дважды|трижды|вдв[оа][е]?)",
    "bounds": r"(?:около|более|свыше|менее|примерно|порядка) (?:\d{1,4}|[а-яё]{2,}) [а-яё]{3,}",
    "years": r"(?:с|в|до|после|к|за|на|по) \d{4} год[ау]?",
    "century": r"[IVX]{1,6} (?:век[а-яё]*|столет[а-яё]*)",
    "times": r"(?:года?|месяц(?:а|ев)?|недел[юи]|лет|дней|день|дня) (?:спустя|назад|ранее|позже|позднее)",
}


def corpus(root):
    for source, folder in SOURCES.items():
        for row in (root / f"{source}.jsonl").read_text().splitlines():
            record = json.loads(row)
            path = root / folder / f"{record['id']}.bank"
            yield source, record, json.loads(path.read_text())


def run(root, review=None):
    counts = {source: Counter() for source in SOURCES}
    kinds = {source: Counter() for source in SOURCES}
    for source, record, bank in corpus(root):
        text = record["text"]
        blocked, _ = _protected(text)
        summary = counts[source]
        summary.update(documents=1, paragraphs=len(text.splitlines()), words=len(words(text)))
        kinds[source].update(item["kind"] for pool in bank.values() for item in pool)
        for tag, pattern in PATTERNS.items():
            for match in re.finditer(r"\b" + pattern + r"\b", text, re.I):
                a, b = match.span()
                if any(blocked[a:b]):
                    continue
                summary[tag] += 1
                if review:
                    left = text[max(a - 60, 0) : a].replace("\n", " ")
                    right = text[b : b + 50].replace("\n", " ")
                    print(tag, source, record["id"], f"{left}[{match[0]}]{right}", file=review)
    return {
        "loose": counts,
        "baseline": {
            source: {
                k: v
                for k, v in sorted(pools.items())
                if re.search(
                    r"count|freq|bound|appro|year|century|tempor|duration|ellip|factor|period|cycle",
                    k,
                )
            }
            for source, pools in kinds.items()
        },
    }


if __name__ == "__main__":
    if len(sys.argv) == 3:
        with open(sys.argv[2], "x") as stream:
            result = run(Path(sys.argv[1]), stream)
    else:
        result = run(Path(sys.argv[1]))
    print(json.dumps(result, indent=2, ensure_ascii=False))
