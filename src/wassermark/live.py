"""Private, stateless HTTP demo. Only web/ and docs/ are public."""
from __future__ import annotations

import argparse
import os
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import asyncio
import json
import logging
from pathlib import Path
import queue
import re
import secrets
import threading
import time
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .live_ar import LiveAR, SOURCES
from .live_mark import ListChannel, MarkError, display_lines, load_book, parse_lines
from .wordcode import example
from .joint import JointReader
from .prose_token import ProseToken
from .minilm import MiniLM

LOG = logging.getLogger('wassermark.server')
NAMES = {'ar': 'Qwen3 0.6B', 'ar4': 'Qwen3 4B Instruct', 'fast': 'Fast-dLLM v2 1.5B'}
AR_PATH = {name: data[2] for name, data in SOURCES.items()}
DIFF_PATH = 'Fast_dLLM_v2_1.5B'


class Params(BaseModel):
    model_config = ConfigDict(extra='forbid')


class Settings(Params):
    channel: Literal['plain', 'words', 'semantic']
    number: int | None = Field(default=None, ge=0, le=15, strict=True)


class Manual(Settings):
    text: str = Field(min_length=1, max_length=14000)


class Detect(Params):
    text: str = Field(min_length=1, max_length=24000)
    kind: Literal["auto","words","semantic"] = "auto"


class Message(Params):
    role: Literal['user', 'assistant']
    content: str = Field(min_length=1, max_length=14000)


class Chat(Settings):
    model: Literal['ar', 'ar4', 'fast']
    messages: list[Message] = Field(min_length=1, max_length=5)
    as_list: bool = False


def check(params: Settings):
    if params.channel == 'plain' and params.number is not None:
        raise MarkError('Без метки нельзя передать число.')
    if isinstance(params, Chat):
        if params.channel=='words' and (params.as_list or params.number not in (0,1,None)):
            raise MarkError('Выберите только метку или один бит для текста.')
        if params.messages[-1].role != 'user' or any(
                row.role != ('user' if i % 2 == 0 else 'assistant')
                for i, row in enumerate(reversed(params.messages))):
            raise MarkError('В истории нарушен порядок реплик.')


def generated_items(text):
    """Normalise only list labels and repeated lines, never reorder prose."""
    lines = text.strip().splitlines()
    bullets = [line for line in lines if re.match(r'^\s*(?:\d{1,2}[).:]|[-*•–—])\s+', line)]
    parsed = parse_lines('\n'.join(bullets if len(bullets) >= 8 else lines))
    return list(dict.fromkeys(parsed))


class Demo:
    def __init__(self, models, encoder, private):
        self.models = Path(models)
        self.encoder_path = Path(encoder)
        self.channel = None
        self.key = load_book(private)
        tok = ProseToken(self.models/'Qwen3-0.6B',method='unigram',seed=0).tok
        self.prose = JointReader.load(tok,private)
        self.lock = threading.Lock()
        self.encoder_lock = threading.Lock()
        self.generation = threading.Lock()
        self.instances = {}
        self.preloading = set()
        self.loaded = set()
        self.errors = set()

    def semantic(self):
        with self.encoder_lock:
            if self.channel is None:
                self.channel = ListChannel(MiniLM(self.encoder_path), self.key, words_only=True)
        return self.channel

    def available(self):
        names = [name for name in ('ar4', 'ar') if (self.models / AR_PATH[name]).is_file()]
        if (self.models / DIFF_PATH / 'model.safetensors').is_file():
            names.insert(1, 'fast')
        return [dict(id=name, name=NAMES[name], ready=name in self.loaded,
                     loading=name in self.preloading, failed=name in self.errors) for name in names]

    def model(self, name):
        if name in self.instances:
            return self.instances[name]
        with self.lock:
            if name in self.instances:
                return self.instances[name]
            self.preloading.add(name)
            try:
                if name == 'fast':
                    import torch
                    from .live_diffusion import LiveDiffusion
                    torch.set_num_threads(1)
                    instance = LiveDiffusion(self.models / DIFF_PATH)
                else:
                    instance = LiveAR(self.models, model=name)
                self.instances[name] = instance
                self.loaded.add(name)
                self.errors.discard(name)
                return instance
            except Exception:
                self.errors.add(name)
                raise
            finally:
                self.preloading.discard(name)

    def warm(self):
        try:
            self.semantic()
        except Exception as exc:
            LOG.error('MiniLM failed to load (%s)', type(exc).__name__)
        for item in self.available():
            try:
                self.model(item['id'])
            except Exception as exc:
                LOG.error('Model failed to load (%s, %s)', item['id'], type(exc).__name__)

    def mark(self, text, settings, *, source='manual'):
        if not text.strip():
            raise MarkError('Получен пустой ответ. Попробуйте переформулировать запрос.')
        current = time.perf_counter()
        if settings.channel == 'plain':
            return dict(text=text, channel='plain', ms=0)
        if settings.channel == 'words':
            if source=='manual':
                output, result = self.prose.embed(text,settings.number)
            else:
                output = text
                result = self.prose.detect(text)
                if not result['detected']:
                    raise MarkError('Сигнал слабый. Детектор не подтвердил метку.')
                if result['number']!=settings.number:
                    raise MarkError('Прочитанный сигнал не совпал с выбранным. Передача не подтверждена.')
            result['text'] = output
        else:
            items = parse_lines(text) if source == 'manual' else generated_items(text)
            output, result = self.semantic().mark(items, settings.number)
            result['text'] = output
        result['ms'] = round((time.perf_counter() - current) * 1000, 2)
        return result

    def detect(self, params):
        current = time.perf_counter()
        if not params.text.strip():
            raise MarkError('Вставьте непустой текст.')
        items = parse_lines(params.text)
        structured = len(re.findall(r"(?m)^\s*(?:[-*•–—]|\d{1,2}[).:])\s+",params.text)) >= 5
        # Choose a single channel from the input structure before scoring.
        # This lets a recipient type a list without bullets or numbered labels.
        lines = params.text.strip().splitlines()
        structured |= 5 <= len(lines) <= 32 and all(0 < len(s.strip()) <= 500 for s in lines)
        if params.kind == 'semantic' or (params.kind == 'auto' and structured):
            result = self.semantic().detect(items)
        else:
            result = self.prose.detect(params.text)
        result['ms'] = round((time.perf_counter() - current) * 1000, 2)
        return result

    async def stream(self, data, request):
        events = queue.SimpleQueue()
        stop = threading.Event()
        begin = time.perf_counter()

        def run():
            last = 0.
            first = None
            try:
                events.put(dict(type='phase', phase='start' if data.model in self.loaded else 'load'))
                model = self.model(data.model)
                if stop.is_set():
                    return
                messages = [dict(role=r.role, content=r.content) for r in data.messages]
                start = time.perf_counter()
                events.put(dict(type='phase', phase='generate'))

                def show(f, content):
                    nonlocal last, first
                    now = time.perf_counter()
                    if content and first is None:
                        first = round(now-start, 3)
                    if now-last > .125 or f >= 1:
                        events.put(dict(type='partial', text=content, fraction=float(f)))
                        last = now

                as_list = data.as_list or data.channel == 'semantic'
                seed = secrets.randbelow(2**30)
                if data.channel == 'words':
                    race = self.prose.reader(data.number,family=data.model)
                    if data.model=='fast':
                        text = model.generate(messages,as_list=False,seed=seed,progress=show,
                            cancelled=stop.is_set,prose=True,temperature=.5,length='detailed',
                            race=race,number=data.number)
                    else:
                        from .projected_race import generate_ar
                        text,_ = generate_ar(model,race,messages,seed=seed,mode='marked',
                            bit=data.number,limit=482,progress=show,cancelled=stop.is_set,
                            length='detailed',incremental=True)
                else:
                    kwargs = {'length':'original' if as_list else 'detailed'}
                    if data.model=='fast' and not as_list:
                        kwargs.update(temperature=.5,prose=True)
                    text = model.generate(messages,as_list=as_list,progress=show,seed=seed,
                                          cancelled=stop.is_set,**kwargs)
                seconds = time.perf_counter()-start
                if stop.is_set():
                    return
                if not text.strip():
                    raise MarkError('Модель не вернула текста. Измените формулировку.')
                events.put(dict(type='phase', phase='mark' if data.channel != 'plain' else 'finish'))
                try:
                    output = self.mark(text, data, source=data.model)
                except MarkError as err:
                    output = dict(text=text, channel='unconfirmed', warning=str(err))
                output.update(type='answer', seconds=round(seconds, 3), first=first,
                              total=round(time.perf_counter()-begin, 3), model=data.model)
                events.put(output)
            except MarkError as exc:
                events.put(dict(type='error', detail=str(exc)))
            except Exception as exc:
                if not stop.is_set():
                    LOG.error('Inference failed (%s, %s)', data.model, type(exc).__name__)
                    events.put(dict(type='error', detail='Ошибка запуска модели. Выберите другую модель или повторите запрос.'))
            finally:
                self.generation.release()
                events.put(None)

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        last = time.monotonic()
        try:
            while not await request.is_disconnected():
                if events.empty():
                    await asyncio.sleep(.035)
                    if time.monotonic()-last > 3:
                        yield b'{"type":"pulse"}\n'
                        last = time.monotonic()
                    continue
                event = events.get()
                if event is None:
                    break
                yield (json.dumps(event, ensure_ascii=False)+'\n').encode()
                last = time.monotonic()
        finally:
            stop.set()


def app_for(service, docs, *, warm=False):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware('http')
    async def no_store(request, call_next):
        if request.url.path.startswith('/api/'):
            if request.method == 'POST':
                length = request.headers.get('content-length', '0')
                if not length.isdecimal() or len(length) > 7 or not 1 <= int(length) <= 120000:
                    return JSONResponse({'detail': 'Слишком большой запрос.'}, status_code=413)
                if (request.headers.get('x-wassermark') != '1' or
                        request.headers.get('content-type', '').partition(';')[0] != 'application/json' or
                        request.headers.get('sec-fetch-site') == 'cross-site'):
                    return JSONResponse({'detail': 'Разрешены только запросы приложения.'}, status_code=403)
        response = await call_next(request)
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'no-referrer'
        return response

    @app.exception_handler(MarkError)
    async def invalid(request, exc):
        return JSONResponse({'detail': str(exc)}, status_code=422)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        return JSONResponse({'detail': 'Проверьте длину и формат введённых данных.'}, status_code=422)

    @app.get('/api/live')
    def live():
        return dict(models=service.available(), busy=service.generation.locked(),
                    encoder=service.channel is not None, clean_text=True, presence=True)

    @app.get('/api/example')
    def example_text():
        return dict(text=example()[0])

    @app.post('/api/mark')
    def mark(data: Manual):
        check(data)
        return service.mark(data.text, data)

    @app.post('/api/detect')
    def detect(data: Detect):
        return service.detect(data)

    @app.post('/api/chat')
    async def chat(data: Chat, request: Request):
        check(data)
        if data.model not in {r['id'] for r in service.available()}:
            raise MarkError('Модель недоступна на этом компьютере.')
        if not service.generation.acquire(blocking=False):
            return JSONResponse({'detail': 'Уже идёт генерация. Дождитесь окончания и повторите запрос.'},
                                status_code=409)
        return StreamingResponse(service.stream(data, request), media_type='application/x-ndjson',
                                 headers={'X-Accel-Buffering':'no'})

    web = Path(docs).resolve().parent / 'web'
    @app.get('/chat')
    @app.get('/detector')
    def live_page():
        return FileResponse(web / 'index.html')

    app.mount('/lab', StaticFiles(directory=web), name='lab')
    app.mount('/', StaticFiles(directory=docs, html=True), name='public')
    if warm:
        threading.Thread(target=service.warm, daemon=True).start()
    return app


def main():
    import uvicorn
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--docs', type=Path, default=Path('docs'))
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--encoder', type=Path, required=True)
    parser.add_argument('--private', type=Path, required=True)
    parser.add_argument('--port', type=int, default=3000)
    parser.add_argument('--host', default='127.0.0.1')
    args = parser.parse_args()
    for path in (args.models, args.encoder, args.private):
        if path.resolve().is_relative_to(args.docs.resolve()):
            parser.error('Models and demo keys must be outside the public directory')
    app = app_for(Demo(args.models, args.encoder, args.private), args.docs, warm=True)
    uvicorn.run(app, host=args.host, port=args.port, access_log=False, log_level='warning')


if __name__ == '__main__':
    main()
