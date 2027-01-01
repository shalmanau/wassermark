"""Local editor assembly and verified minimum-risk writing in ordinary prose.

The receiver does not know the proposal generator, any of its settings or the
original document. The optional four-byte framing shares the legacy compact
transition signal; a smaller general frame takes priority when available.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from math import isfinite
from types import SimpleNamespace
from typing import Iterable

from .meaning_boundary import columns
from .meaning_care import Care
from .meaning_frame import serialize
from .meaning_junction import Junction
from .meaning_junction import frame as junction_frame
from .meaning_literal import accepts_flexible, literal, protected_frame, squeeze
from .meaning_pressure import Discourse, Style
from .meaning_protocol import recover as read
from .meaning_select import capacity, select
from .meaning_skeleton import Skeleton
from .meaning_skeleton import frame as skeleton_frame
from .meaning_sparse import Found
from .meaning_text import (
    SEED,
    WIDTH,
    WORD_RE,
    Edit,
    Encoded,
    _pieces,
    _Profile,
    apply,
    valid_message,
    words,
)

_DIGITS = re.compile(r"\d+")
_TAIL = re.compile(r"[.!?…\n\r]")


def _valid(text, edit, blocked):
    a, b, v = edit.start, edit.end, edit.text
    if (
        not 0 <= a < b <= len(text)
        or not v
        or not isfinite(edit.cost)
        or edit.cost < 0
        or any(blocked[a:b])
        or b - a > 520
        or len(v) > 520
    ):
        return False
    old = text[a:b]
    if (
        not old[0].isalnum()
        or not old[-1].isalnum()
        or not v[0].isalnum()
        or not v[-1].isalnum()
        or _TAIL.search(old + v)
        or words(old) == words(v)
    ):
        return False
    if edit.kind.startswith("values-"):
        from .meaning_values import equivalent

        if not equivalent(old, v, edit.kind):
            return False
    elif _DIGITS.findall(old) != _DIGITS.findall(v) and not edit.kind.startswith("forms-count"):
        return False
    # The writer may copy existing typography but must never add invisible
    # characters, links, indices, special separators, new lines or quotes.
    if any(not c.isprintable() and c not in "\u00a0\u202f" for c in v):
        return False
    if any(v.count(c) > old.count(c) for c in '\u00a0\u202f«»“”"()[]<>_'):
        return False
    if any(c in v and c not in old for c in "\u115f\u1160\u2800\u3164\uffa0"):
        return False
    return True


def _price(text, e):
    """Charge for a new echo and for many changes within a short span."""
    before, after = words(text[e.start : e.end]), words(e.text)
    introduced = Counter(after) - Counter(before)
    echo = 0
    if introduced:
        left = words(text[max(0, e.start - 150) : e.start])[-14:]
        right = words(text[e.end : e.end + 150])[:14]
        for word in introduced:
            if word.isdigit():
                continue
            if (left and left[-1] == after[0] == word) or (right and right[0] == after[-1] == word):
                return None
            if len(word) >= 4 and word in left + right:
                echo += 1
    # Make isolated high-risk edits costlier than two low-risk ones.
    cost = 0.45 + max(0.2, e.cost) ** 2 + 0.09 * max(0, len(introduced) - 1) + echo * 1.35
    return replace(e, cost=round(cost, 3))


_ATTRIBUTION = re.compile(
    r"(?im)^[^\r\n]{0,460}\b(?:пишет|писал[аи]?|пишут|говорил[аи]?|сказал[аи]?|говорит|"
    r"цитирую|заявил[аи]?|вспоминал[аи]?|приводит|сообщал[аи]?|отмечал[аи]?|утверждал[аи]?|"
    r"цитата|следующим образом|такими словами)\b[^\n\r]{0,240}:[ \t]*$"
)
_HEADING = re.compile(r"[А-ЯЁA-Z][\w ,–-]{1,60}")


def _protected_blocks(text):
    """Also preserve detached quotations introduced with a reporting colon."""
    from .meaning_mentions import _protected

    blocked, _ = _protected(text)
    for m in _ATTRIBUTION.finditer(text):
        for part in re.finditer(r"[^\r\n]+", text[m.end() :]):
            s = part[0].strip()
            if _HEADING.fullmatch(s):
                break
            a = m.end() + part.start()
            b = m.end() + part.end()
            blocked[a:b] = b"\1" * (b - a)
            if s.startswith(("«", "“", '"')) and s.endswith(("».", "”.", '".', "»", "”", '"')):
                break
    return blocked


def _span_key(text, e):
    """Deduplicate copies of one change that keep different unchanged words."""
    source = text[e.start : e.end]
    replacement = e.text
    stop = min(len(source), len(replacement))
    l = 0
    while l < stop and source[l] == replacement[l]:
        l += 1
    r = 0
    while r < stop - l and source[-1 - r] == replacement[-1 - r]:
        r += 1
    return e.start + l, e.end - r, replacement[l : len(replacement) - r]


def _case_evidence(text):
    """Mark probable proper names that can also denote common nouns."""
    from .meaning_editor import sentences
    from .meaning_syntax import _morphology

    marked = set()
    for _, sent in sentences(text):
        for i, m in enumerate(WORD_RE.finditer(sent)):
            value = m[0]
            if i and len(value) >= 3 and value.istitle():
                marked.add(value.lower())
    try:
        morph = _morphology()
    except (ImportError, RuntimeError):
        morph = None

    @lru_cache(maxsize=256)
    def isname(name):
        return name in marked or (
            morph is not None
            and any(
                {"Name", "Surn", "Patr", "Orgn", "Geox"} & parse.tag.grammemes
                for parse in morph.parse(name)
                if parse.is_known
            )
        )

    def caseok(edit):
        source = WORD_RE.findall(text[edit.start : edit.end])
        if not source or not source[0][0].isupper():
            return True
        dest = WORD_RE.findall(edit.text)
        for word in source:
            if len(word) < 3 or not word.istitle() or word in dest:
                continue
            if word.lower() in dest and isname(word.lower()):
                return False
        return True

    return caseok


def prepare(text, edits: Iterable[Edit], *, compose=True):
    """Reject malformed spans. Merge duplicates before counting any variants."""
    from .meaning_provider import _whole

    blocked = _protected_blocks(text)
    care = Care(text)
    caseok = _case_evidence(text)
    seen = {}

    def add(e, composite=False):
        if not _valid(text, e, blocked) or not _whole(text, e.start, e.end):
            return
        if not caseok(e) or not care.valid(e):
            return
        # Both halves can be valid in isolation, e.g. "более" → "свыше"
        # and "12" → "чем 12". Their juxtaposition need not be grammatical.
        if re.search(r"\bсвыше\s+чем\b", e.text + text[e.end : e.end + 5], re.I):
            return
        if e.kind.startswith("flex-group"):
            context = text[max(e.start - 45, 0) : e.end + 45]
            # Do not reverse a conventional chronology or correlate with
            # outcomes in the order they were introduced.
            if re.search(
                r"\b(?:рождени\w*|смерт\w*|брак\w*|соответственно|"
                r"начал\w*|завершени\w*|открыти\w*|закрыти\w*)\b",
                context,
                re.I,
            ):
                return
        if e.kind.endswith("additive-intro") and re.match(
            r"\s*,?\s*(?:что|кто|как|чтобы|эт\w*)\b", text[e.end :], re.I
        ):
            return
        if e.kind.endswith("adversative"):
            # The structural forms pass checks both coordinated phrases.
            # Do not let a weaker second generator bypass those checks.
            return
        if e.kind.startswith("flex-adverb") and "также" in words(e.text):
            return
        # Do not front a subject across a relative connective (после чего,
        # в результате чего, ...), or split an impersonal construction.
        if e.kind.startswith("flex-"):
            original = words(text[e.start : e.end])
            if "чего" in original or "которого" in original or "которой" in original:
                return
            if (
                e.kind == "flex-frame-subject"
                and original
                and original[0] in ("с", "со")
                and "все" in original
            ):
                return
        if e.kind in ("substitute", "forms-now") and (
            "сегодня" in words(text[e.start : e.end]) or "сегодня" in words(e.text)
        ):
            # A single day is not necessarily synonymous with the present era.
            return
        scored = e if composite else _price(text, e)
        if scored:
            key = _span_key(text, e)
            if key not in seen or scored.cost < seen[key].cost:
                seen[key] = scored

    for e in edits:
        # Preserve sentence capitals even with a missing space after a
        # full stop. A spelled-out initial number needs a capital too.
        first = text[e.start : e.start + 1]
        if (
            (first.isupper() or first.isdigit() and e.kind.startswith(("forms-count", "values-count")))
            and e.text[:1].islower()
            and (not text[:e.start].strip() or re.search(r"[.!?…]\s*$", text[:e.start]))
        ):
            e = replace(e, text=e.text[0].upper() + e.text[1:])
        add(e)
    if compose:
        for combined in _together(text, sorted(seen.values(), key=lambda e: (e.start, e.end))):
            add(combined, True)
    return tuple(sorted(seen.values(), key=lambda e: (e.start, e.end, e.cost, e.text)))


def _together(text, edits):
    """Compose a move with a replacement that stays inside one moved block.

    Only match a unique sequence of whole tokens copied unchanged. A change
    on a neighbouring word also has to be projected as a single option to
    avoid charging its boundary link twice.
    """
    for j, left in enumerate(edits):
        for k in range(j + 1, len(edits)):
            right = edits[k]
            if right.start > left.end + 3:
                break
            if left.end <= right.start:
                gap = text[left.end : right.start]
                if (
                    not gap.isspace()
                    or left.kind == right.kind
                    or left.kind.startswith("substitute")
                    and right.kind.startswith("substitute")
                ):
                    continue
                new = left.text + gap + right.text
                yield Edit(left.start, right.end, new, left.cost + right.cost + 1.5, "adjacent")
                continue
            outer, inner = (right, left) if left.start == right.start else (left, right)
            if (
                inner.end > outer.end
                or outer.end - outer.start <= inner.end - inner.start
                or not outer.kind.startswith("flex")
                or inner.kind.startswith("flex")
                or outer.kind.startswith("flex-part")
                or inner.kind.startswith(
                    (
                        "forms-relative",
                        "forms-participle",
                        "forms-pronoun",
                        "forms-recover",
                        "forms-more",
                        "dense-since",
                        "forms-where",
                    )
                )
            ):
                continue
            cut = text[inner.start : inner.end]
            pattern = r"(?<!\w)" + re.escape(cut) + r"(?!\w)"
            old = text[outer.start : outer.end]
            if (
                len(re.findall(pattern, old, re.I)) != 1
                or len(re.findall(pattern, outer.text, re.I)) != 1
            ):
                continue

            def change(match):
                v = inner.text
                if match[0][0].isupper() and cut[0].islower():
                    return v[0].upper() + v[1:]
                if match[0][0].islower() and cut[0].isupper():
                    return v[0].lower() + v[1:]
                return v

            new = re.sub(pattern, change, outer.text, flags=re.I)
            if outer.text[0].isupper() and new[0].islower():
                continue
            yield Edit(outer.start, outer.end, new, outer.cost + inner.cost + 1.1, "inside")


def _select(options, variants, target, width):
    """Keep the original option indices, even when pruning costly proposals."""
    if not target or capacity(options) + 5 < width:
        return
    picks = select(options, target, width)
    if picks:
        yield tuple(sorted((variants[i] for i in picks), key=lambda e: e.start))


def _risk(chosen):
    # If two otherwise good edits repeat the same new expression or sit
    # unusually close, prefer a less conspicuous verified alternative.
    risk = sum(e.cost for e in chosen)
    risk += sum(0.6 for a, b in zip(chosen, chosen[1:]) if b.start - a.end < 24)
    risk += sum(0.75 * (k - 1) ** 2 for k in Counter(e.text.lower() for e in chosen).values())
    return round(risk, 4)


def write(
    text,
    message,
    bank,
    *,
    protect=True,
    reprice=True,
    flexible=True,
    discourse=True,
    frontier=None,
    prior=False,
    alphabets=True,
    review=True,
):
    """Try sentence protection only if the editorial cost stays comparable."""
    if not valid_message(message) or not bank:
        return
    p = _pieces(text)
    if not p.n:
        return
    value, size = serialize(message)
    extra = literal(message)
    frames = [(False, extra[0], extra[1], "F")] if extra else [(False, value << 11, size + 13, "B")]
    if protect:
        frames.append((True, None, None, "A"))
        projected, span = skeleton_frame(message)
        frames.append((False, projected, span, "H"))
        frames.append((False, *junction_frame(message), "J"))
        if alphabets:
            from .meaning_alphabets import frame
            from .meaning_junction import eligible

            packed = frame(message)
            if packed and eligible(len(p.tokens), packed[1]):
                frames.extend((False, *packed, mode) for mode in ("K", "L"))
    if reprice:
        if discourse and review:
            from .meaning_reviewcost import ReviewCost
            style = ReviewCost(text)
        else:
            style = Discourse(text) if discourse else Style(text)
        search, price = style.search, style.price
    else:
        search, price = _select, _risk
    best, packet = float("inf"), None
    for safe, goal, width, method in frames:
        pr = (
            Junction(p)
            if method in ("J", "L")
            else Skeleton(p)
            if method == "H"
            else _Profile(p, safe, SEED)
        )
        if safe:
            width = pr.check + size + 2
            goal = value << pr.check
            alt = protected_frame(pr, extra)
            if alt and alt[1] < width:
                goal, width = alt
                method = "G"
            if width > p.n * 6:
                continue
        if width > WIDTH:
            continue
        choices, variants = columns(pr, bank, width)
        if not choices:
            continue
        target = (goal ^ pr.value()) & ((1 << width) - 1)
        bonus = 1.17 if safe or method in ("J", "L") else 1.12 if method == "H" else 1.0
        if not prior and accepts_flexible(message) and (safe or method in ("H", "J")):
            bonus = 1.25
        cases = [(choices, target, width)]
        if flexible and method == "F" and accepts_flexible(message):
            cases.append(
                ([replace(c, delta=squeeze(c.delta)) for c in choices], squeeze(target), width - 1)
            )
        for opts, need, n in cases:
            for chosen in search(opts, variants, need, n):
                total = price(chosen) / bonus
                if total >= best and (
                    frontier is None
                    or (method in frontier and price(chosen) >= frontier[method][0])
                ):
                    continue
                marked = apply(text, chosen)
                if not isinstance(got := read(marked), Found) or got != Found(message, method):
                    continue
                encoded = Encoded(marked, chosen, safe, n)
                if frontier is not None:
                    frontier[method] = price(chosen), encoded
                if total < best:
                    best, packet = total, encoded
    return packet


def _working_part(text, limit=2300):
    """Bound analysis on very long input while preserving every original offset."""
    from .meaning_editor import sentences

    found = 0
    stop = 0
    for start, s in sentences(text):
        found += len(WORD_RE.findall(s))
        if found > limit and stop:
            return text[:stop]
        stop = start + len(s)
        if found > limit:
            return text[: min(stop, 16000)]
    return text


@lru_cache(maxsize=1)
def _resources(folder):
    from .meaning_graph import Graph

    return SimpleNamespace(graph=Graph(folder / "graph.json"))


def ready(folder):
    return (folder / "parser" / "russian-syntagrus.udpipe").is_file() and (
        folder / "graph.json"
    ).is_file()


def warmup(folder):
    from . import meaning_substitute
    from .meaning_syntax import _load

    _load("ru", (folder / "parser").resolve())
    if (folder / meaning_substitute.FILE).is_file():
        _resources(folder)
        meaning_substitute._load(folder)


def propose(editor, text, *, progress=lambda s: None):
    """Build the same document-specific options regardless of the message."""
    import time

    from . import (
        meaning_attribution,
        meaning_dense,
        meaning_flex,
        meaning_forms,
        meaning_reference,
        meaning_substitute,
        meaning_values,
    )
    from .meaning_style import surface
    from .meaning_syntax import parse_session
    from .meaning_text import CannotWrite

    until = time.monotonic() + editor.seconds
    fragment = _working_part(text)
    folder = editor.path

    def check(note):
        if time.monotonic() >= until:
            raise CannotWrite("Проверка заняла слишком долго. Исходный текст сохранён.")
        progress(note)

    with parse_session():
        check("Разбираю связи между словами…")
        pools = dict(flex=meaning_flex.edits(fragment, folder))
        check("Проверяю грамматические варианты…")
        pools["forms"] = meaning_forms.edits(fragment, folder)
        pools["reference"] = meaning_reference.edits(fragment, folder)
        pools["dense"] = meaning_dense.edits(fragment, folder)
        pools["attribution"] = meaning_attribution.edits(fragment, folder)
        pools["values"] = meaning_values.edits(fragment, folder)
        pools["legacy"] = surface(fragment, list(editor.fast_edits(fragment, until)))
        check("Проверяю выбор слов в контексте…")
        pools["substitute"] = []
        if (folder / meaning_substitute.FILE).is_file():
            resources = _resources(folder)
            try:
                pools["substitute"] = meaning_substitute.edits(
                    fragment, folder, models=resources, minimum=0.70, careful=True
                )
            finally:
                resources.graph.parse.cache_clear()
        check("Выбираю сочетание правок…")
    return pools


def outside(edits, preserve, *, text=None):
    """Freeze source spans and insertions at the same inter-word boundary.

    Inserting a word between X and Y can be represented as extending either
    X on the right or Y on the left. A veto of either must forbid both.
    """
    def allowed(e):
        for a, b in preserve:
            if e.start < b and e.end > a:
                return False
            if text is None:
                continue
            if e.start >= b and not text[b:e.start].strip():
                if e.text.endswith(" " + text[e.start:e.end]):
                    return False
            if e.end <= a and not text[e.end:a].strip():
                if e.text.startswith(text[e.start:e.end] + " "):
                    return False
        return True

    return tuple(e for e in edits if allowed(e))


def _unsafe(text, e):
    """Cases in which local alternatives do not compose or may change the referent."""
    if e.kind == "reference-personal-full":
        # A family name alone does not establish a first name. Other
        # family members may occur under different spellings or inflections.
        return True
    new = words(e.text)
    old = words(text[e.start:e.end])
    if not new or not old:
        return True
    if any(x == y for x, y in zip(new, new[1:])):
        return True
    left, right = text[max(0, e.start - 450):e.start], text[e.end:e.end + 110]
    if e.kind.startswith(("flex-", "structure-")) or e.kind in ("inside", "adjacent"):
        # A title is normally introduced by the immediately preceding noun.
        if right.lstrip().startswith(("«", "“", '"')) and old[-1:] != new[-1:]:
            return True
    if e.kind.startswith("flex-group"):
        if re.match(r"^\s+(?:и|или|либо|а|но)\b", right, re.I):
            return True
        clause = _TAIL.split(left)[-1]
        if re.search(r"\b(?:следом|затем|сначала|последовательно|поочередно|поочерёдно)\b",
                     clause, re.I):
            return True
    if e.kind in ("substitute", "inside", "adjacent"):
        # A temporal adverb and a logical consequence may look identical
        # locally. Inspect the antecedent in the entire preceding clause.
        clause = _TAIL.split(left)[-1]
        if "тогда" in old and "тогда" not in new and re.search(r"\bесли\b", clause, re.I):
            return True
        if re.search(r"\bне\s+$", left, re.I) and (
            old[0] in {"ранее", "позднее", "раньше", "позже"} or right.lstrip()[:1].isdigit()
        ):
            return True
    return False


def safe_bank(text, bank):
    """Remove unsafe alternatives and composite versions containing them."""
    rejected = [e for e in bank if _unsafe(text, e)]
    if not rejected:
        return bank
    excluded = set(rejected)
    return tuple(e for e in bank if e not in excluded and (
        e.kind not in ("inside", "adjacent") or not any(
            e.start <= r.start and r.end <= e.end for r in rejected
        )
    ))


def checked_write(text, message, bank, *, protect=True):
    """One bounded reallocation if the solution fails the final linguistic check."""
    result = write(text, message, bank, protect=protect)
    if result is None:
        return None
    trimmed = safe_bank(text, bank)
    if len(trimmed) == len(bank) or set(result.edits).issubset(trimmed):
        return result
    return write(text, message, trimmed, protect=protect)


def hide_local(editor, text, message, *, short, progress, preserve=()):
    from .meaning_boundary import bound
    from .meaning_editor import _bits
    from .meaning_literal import minimum_required as required
    from .meaning_protocol import choose
    from .meaning_short import WIDTH as SHORT
    from .meaning_short import supported
    from .meaning_text import CannotWrite

    if not valid_message(message):
        raise CannotWrite("Проверьте размер и символы сообщения.")
    if short and not supported(message):
        raise CannotWrite("В этом режиме можно спрятать одну букву или цифру.")
    pools = propose(editor, text, progress=progress)
    bank = prepare(text, (e for group in pools.values() for e in group))
    if preserve:
        bank = outside(bank, preserve, text=text)
    from .meaning_transport import write as deliver
    from .meaning_message import pack
    from .meaning_channel import CHECKS
    from .meaning_burst import receive

    bank = preserve_speech(text, safe_bank(text, bank))
    packet = deliver(text, message, bank, release=True)
    if packet:
        return packet
    if short and bank:
        packet = choose(text, message, bank, short=True)
        if packet and isinstance(got := receive(packet.text), Found) and got.message == message:
            return packet
    if preserve:
        raise CannotWrite(
            "Без этой правки не удалось записать то же сообщение. Прежний вариант сохранён."
        )
    width = SHORT if short else required(message, len(words(text)))
    if not short and (packed := pack(message)) is not None:
        width = min(width, packed[1] + min(CHECKS.values()))
    cap = int(bound(text, bank))
    if cap < width:
        extra = (
            " Для длинного текста разбираются первые 2 300 слов." if len(words(text)) > 2300 else ""
        )
        raise CannotWrite(
            f"Сообщение не поместилось. После отбора правок доступно до {_bits(cap)}. "
            f"Для записи с проверкой нужно {_bits(width)}. "
            "Добавьте связный текст или сократите сообщение." + extra
        )
    raise CannotWrite(
        "Подходящие правки есть, но надёжная запись не получилась. "
        "Исходный текст сохранён. Добавьте ещё один абзац или сократите сообщение."
    )


def preserve_speech(text, bank):
    """S215. Plain-text extracts can drop quote marks and keep a colon.

    The entire next block may be verbatim. Do not edit an ambiguous
    passage, even via a composite operation anchored outside it.
    """
    drop = bytearray(len(text))
    following = False
    for line in re.finditer(r"[^\r\n]+", text):
        s = line[0]
        if not s.strip():
            continue
        a, b = line.span()
        if following or re.match(r'^\s*[—–-]\s+', s):
            drop[a:b] = b'\1' * (b - a)
        elif (lead := re.search(r''':[ \t]+(?=[A-ZА-ЯЁІЇЄЎ«“"„‘’'—–…]|\.{3})''', s)):
            c = a + lead.start()
            drop[c:b] = b'\1' * (b - c)
        following = s.rstrip().endswith(':')
    return tuple(e for e in bank if not any(drop[e.start:e.end]))
