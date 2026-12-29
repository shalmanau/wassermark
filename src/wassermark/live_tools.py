"""Mode selection for the private demo. No memoisation of submitted content."""
from __future__ import annotations

import re
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .exercise_reader import ExerciseKey
from .live_archive import Archive
from .live_payload_archive import PayloadArchive
from .live_events import EventChannel, pack_payload
from .live_experimental import Experimental
from .live_mark import MarkError, parse_lines
from .live_prose import Paragraph
from .live_studio import Studio
from . import live_tiles
from .live_examples import Lessons, Examples
from .wordcode import words
from .word_index import suffix, PRICE as INDEX_PRICE
from .robust_words import ALPHA as EDIT_ALPHA


class Params(BaseModel):
    model_config = ConfigDict(extra='forbid')


class Encode(Params):
    profile: Literal['prose', 'index', 'prose_known', 'chemistry', 'geography', 'panel', 'trail', 'events', 'train', 'pump', 'heater', 'grammar', 'story',
                     'daylight', 'edit', 'order', 'picnic', 'concert']
    format: Literal['only', 'decimal', 'hex', 'binary', 'utf8']
    value: str = Field(default='', max_length=128)
    lang: Literal['ru', 'en', 'de'] = 'ru'
    source: str = Field(default='', max_length=24000)
    demo: bool = False


class Detect(Params):
    text: str = Field(min_length=1, max_length=24000)
    kind: Literal['auto', 'prose', 'prose_known', 'index', 'words', 'semantic', 'events', 'tiles', 'lesson', 'studio', 'demo', 'archive', 'payloads',
                  'paper', 'rim', 's32', 'local', 'heads'] = 'auto'
    example: str = Field(default='', max_length=64)
    alpha: Literal[.01, .001] | None = None
    detailed: bool = False


class Translation(Params):
    text: str = Field(min_length=1, max_length=24000)
    target: Literal['en', 'ru']


def timed(result, start):
    return dict(result, ms=round((time.perf_counter()-start)*1000, 2))


def limit(result, budget):
    """The legacy readers operate at .01. Never infer a payload below cutoff."""
    result = dict(result, alpha=budget)
    if result['detected'] and result['p'] > budget:
        result.update(detected=False, number=None)
    elif result['detected'] and result.get('rule_p', 0) > budget:
        result.update(number=None, ambiguous=True)
    return result


class LiveTools:
    def __init__(self, tok, private):
        self.events = EventChannel(private)
        self.paragraph = Paragraph(self.events.key.prose)
        self.drawings = live_tiles.Drawings(self.events.key.prose)
        self.lessons = Lessons(self.events.key.prose)
        self.studio = Studio(tok, self.events.key)
        self.public = Studio(tok, ExerciseKey.demo(2039), demo=True)
        self.experiment = Experimental(tok, self.events.key.prose)
        self.archive = Archive(tok)
        self.payloads = PayloadArchive(tok)

    def encode(self, request):
        start = time.perf_counter()
        if request.profile in ('prose', 'index', 'prose_known'):
            if request.demo:
                raise MarkError('Для своего текста используется локальный ключ.')
            result = self.paragraph.encode(request.source, request.format, request.value,
                                           profile=request.profile)
        elif request.profile in ('chemistry', 'geography'):
            result = self.lessons.create(request)
        elif request.profile in ('panel', 'trail'):
            result = self.drawings.create(request)
        elif request.profile == 'events' and not request.demo:
            if request.source:
                raise MarkError('Режим заказов сам составляет вымышленный сюжет.')
            result = self.events.create(request.format, request.value, request.lang)
        else:
            width = 64 if request.profile in ('events', 'edit', 'picnic', 'concert') else 16
            raw = pack_payload(request.format, request.value, max_bits=width)
            studio = self.public if request.demo else self.studio
            result = studio.create(request.profile, raw, lang=request.lang, source=request.source)
        kind = 'demo' if request.demo else result['channel']
        return timed(dict(result, profile=request.profile, reader=kind), start)

    def capacity(self, request):
        if request.profile != 'prose' or request.demo:
            raise MarkError('Оценка доступна для своего текста на локальном ключе.')
        return self.paragraph.estimate(request.source, request.format, request.value)

    def detect(self, service, params):
        if not params.text.strip():
            raise MarkError('Вставьте непустой текст.')
        start = time.perf_counter()
        result = self._read(service, params)
        return timed(result, start)

    def _read(self, service, params):
        text, kind = params.text, params.kind
        budget = params.alpha or .01
        if kind == 'auto' and budget != .01:
            raise MarkError('Для уровня 0,1% выберите конкретный метод проверки.')
        if kind == 'tiles':
            return self.drawings.detect(text)
        # Deterministic, public routing. For an eligible shape this is the only
        # branch tried. No combined search across alternative story keys.
        if kind in ('auto', 'studio', 'demo') and len(text) >= 89:
            plan = live_tiles.extract(text)
            if plan is not None and plan.price:
                return self.drawings.detect(text, demo=kind == 'demo', plan=plan)
        # Test eligibility of both school subjects before opening either book.
        if kind == 'lesson' or (kind in ('studio', 'demo') and Examples.matches(text)):
            return self.lessons.detect(text, demo=kind == 'demo')
        if kind == 'auto' and Examples.matches(text):
            # A story about cities may also be a normal paragraph. Preserve
            # its original readers, reserving the lesson budget even on a miss.
            budget -= .001
            lesson = self.lessons.detect(text)
            if lesson['detected']:
                return lesson
        if kind == 'prose':
            return self.paragraph.detect(text)
        if kind == 'prose_known':
            return self.paragraph.codec.read_known(text, params.example)
        if kind == 'index':
            return self.paragraph.index.detect(text)
        if kind == 'auto':
            if suffix(text):
                budget -= INDEX_PRICE
                appendix = self.paragraph.index.detect(text)
                if appendix['detected']:
                    return appendix
            # Public capacity determines the price before any secret decision.
            # It is reserved even on a miss. Events and studio each use
            # at most .001 when routed exclusively by the public frame.
            cost = self.paragraph.cost(text)
            if cost:
                budget -= cost
                rewritten = self.paragraph.detect(text)
                if rewritten['detected']:
                    return rewritten
        bullets = len(re.findall(r"(?m)^\s*(?:[-*•–—]|\d{1,2}[).:])\s+", text)) >= 5
        if kind == 'events' or (kind == 'auto' and not bullets and self.events.matches(text)):
            return self.events.detect(text)
        if kind == 'archive':
            return self.archive.detect(params.example, text, budget, detailed=params.detailed)
        if kind == 'payloads':
            return self.payloads.detect(params.example, text, budget)
        if kind == 'paper':
            from .live_paper import prepare
            part = prepare(text)
            return dict(self.public.detect(part, params.alpha or .001), fragment=part)
        if kind in ('studio', 'demo'):
            return (self.public if kind == 'demo' else self.studio).detect(text, params.alpha or .001)
        if kind in ('rim', 's32', 'heads', 'local'):
            if len(words(text)) > 600:
                raise MarkError('Для экспериментальной проверки выберите до 600 слов.')
            return self.experiment.detect(kind, text, budget)
        if kind == 'words':
            return limit(service.prose.detect(text), budget)
        if kind == 'semantic':
            return limit(service.semantic().detect(parse_lines(text)), budget)

        # Auto never tries demo/archive keys. Select public frames *before*
        # scoring, then reserve the structural search price even on a miss.
        if not bullets and self.studio.matches(text):
            return self.studio.detect(text)
        structure = self.studio.structural(text)
        if structure:
            if structure['detected'] or structure['reason'] == 'conflict':
                return structure
            budget -= structure['cost']
            if budget <= 0:
                return structure
        lines = text.strip().splitlines()
        is_list = bullets
        is_list |= 5 <= len(lines) <= 32 and all(0 < len(s.strip()) <= 500 for s in lines)
        if is_list:
            return limit(service.semantic().detect(parse_lines(text)), budget)

        # Reserve the raw editor price to keep the one-edit decision available.
        # The JointReader also includes it. Re-testing at the reduced budget
        # below is conservative even without any independence assumption.
        if budget >= EDIT_ALPHA:
            manual = service.prose.editor.detect(text)
            if manual['detected']:
                return manual
            budget -= EDIT_ALPHA
        if len(words(text)) > 600:
            return limit(service.prose.detect(text), budget)
        # Fixed split for the joint legacy reader, S36, S38-H and P8d.
        # The p shown is the chosen test's score against its OWN threshold.
        old = limit(service.prose.detect(text), budget / 2)
        hits = [old] if old['detected'] else []
        for profile, weight in (('rim', .25), ('heads', .125), ('local', .125)):
            hit = self.experiment.detect(profile, text, budget * weight)
            if hit['detected']:
                hits.append(hit)
        if not hits:
            return old
        answers = {(h.get('bits', int(h['number'] is not None)), h['number']) for h in hits}
        if len(answers) > 1:
            return dict(channel='none', detected=False, reason='conflict')
        return min(hits, key=lambda h: h['p'] / (h.get('nominal') or h['alpha']))
