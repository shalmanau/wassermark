"""A two-field, output-only prose reader and a local editor on one page."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import threading
import unicodedata
import re
from typing import Protocol

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse

from .meaning_literal import minimum_required as local_width
from .meaning_text import valid_message, words, Encoded, CannotWrite, apply

from .meaning_short import WIDTH as SHORT_WIDTH, supported
from .meaning_protocol import Conflict
from .meaning_burst import receive as recover
from .meaning_ladder import read16
from .meaning_bag import read
from .meaning_provider import InvalidInput, MAX_RESPONSE, prompt

STATIC = Path(__file__).with_name("studio")
LIMIT = 140_000
REQUEST_LIMIT = 960_000


class Writer(Protocol):
    def hide(self, text: str, message: str, *, short: bool = False) -> Encoded | None: ...


def response(detail, ok=False, status=200, **extra):
    return JSONResponse({"ok":ok,"detail":detail,**extra},status_code=status)


def preflight(text, message, *, short=False):
    if not text.strip() or not words(text):
        return False,"Вставьте связный текст."
    if len(text)>LIMIT:
        return False,"Текст слишком длинный. Оставьте до 140 000 знаков."
    if not valid_message(message):
        return False,"Введите сообщение длиной до 96 байт в UTF-8 без управляющих символов."
    if not any(not unicodedata.category(c).startswith("M") and c not in
               " \n\u115f\u1160\u2800\u3164\uffa0" for c in message):
        return False,"Введите хотя бы один видимый знак сообщения."
    if short and not supported(message):
        return False,"Режим «1 знак» принимает одну русскую или латинскую букву либо цифру."
    count = len(words(text))
    size = SHORT_WIDTH if short else local_width(message, count)
    if not short:
        from .meaning_message import pack
        from .meaning_channel import CHECKS
        packed = pack(message)
        if packed:
            size = min(size, packed[1]+min(CHECKS.values()))
    if count < max(8,size//2):
        return False,"Для этого сообщения текст слишком короткий. Добавьте ещё несколько предложений."
    if count < 4*size:
        return True,"Текст короткий. Места для сообщения может не хватить."
    return True,""


def app_for(writer: Writer, *, orbit=None):
    from .meaning_native import ready
    native = bool(getattr(writer, "path", None) and ready(writer.path))
    reader = recover if native else read
    app=FastAPI(openapi_url=None,docs_url=None,redoc_url=None)
    lock=threading.Lock()
    orbit_option=""
    if native and orbit is not None:
        from research.landmark214.web import install
        install(app,lock,writer,*orbit)
        orbit_option='<option value="orbit">8 бит · HEX · пересказ ruT5</option><option value="orbit16">16 бит · HEX · пересказ ruT5</option><option value="orbitfix">8 бит · HEX · ruT5 и удаление</option>'

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method=="POST":
            h=request.headers
            length=h.get("content-length","")
            if (h.get("x-wassermark")!="1" or h.get("sec-fetch-site")=="cross-site" or
                    h.get("content-type","").partition(";")[0].strip().lower()!="application/json"):
                return response("Запрос отклонён.",status=403)
            # The optional editor response is a string in the outer JSON envelope.
            maximum=REQUEST_LIMIT+(2*MAX_RESPONSE if request.url.path=="/api/hide" else 0)
            if not length.isascii() or not length.isdecimal() or len(length)>8 or int(length)>maximum:
                return response("Слишком большой запрос.",status=413)
        result=await call_next(request)
        result.headers.update({
            "Cache-Control":"no-store", "X-Content-Type-Options":"nosniff",
            "Content-Security-Policy":"default-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'",
            "Referrer-Policy":"no-referrer",
        })
        return result

    @app.get("/")
    def page():
        if native:
            return HTMLResponse((STATIC/"index.html").read_text(encoding="utf-8").replace(
                "<body>", '<body data-native="true">').replace(
                '<!-- independent16 -->','<option value="bag16">16 бит · HEX · без порядка</option>'+orbit_option))
        if isinstance(writer,ManualEditor):
            return HTMLResponse((STATIC/"index.html").read_text().replace(
                "<body>", '<body data-manual="true">'))
        return FileResponse(STATIC/"index.html")

    @app.get("/about")
    def about():
        return FileResponse(STATIC/"about.html")

    @app.get("/main.css")
    def css():
        return FileResponse(STATIC/"main.css",media_type="text/css")

    @app.get("/main.js")
    def javascript():
        return FileResponse(STATIC/"main.js",media_type="text/javascript")

    @app.get("/mark.svg")
    def icon():
        return FileResponse(STATIC/"mark.svg",media_type="image/svg+xml")

    def render(text, message, short, progress=None, edits=None, preserve=(), bag16=False):
        if not lock.acquire(False):
            return response("Сейчас обрабатывается другой текст. Попробуйте чуть позже.",status=409)
        try:
            if bag16:
                from .meaning_unordered import hide16
                packet=hide16(writer,text,message,progress,preserve)
            elif edits is not None:
                # The only optional input is a data file, never a command or path.
                from .meaning_command import write_from_proposals
                packet=write_from_proposals(text,message,edits,short=short,progress=progress)
            elif preserve:
                kwargs = {"progress": progress} if progress is not None else {}
                packet = writer.hide(text, message, preserve=preserve, **kwargs)
            elif progress is not None:
                packet=writer.hide(text,message,short=short,progress=progress)
            else:
                packet=writer.hide(text,message,short=True) if short else writer.hide(text,message)
            if packet is None:
                return response("Мало равноценных формулировок. Добавьте текст или загрузите больше вариантов правок.")
            if len(packet.text)>LIMIT:
                return response("После правки текст слишком длинный. Немного сократите его.")
            verification=(read16 if bag16 else reader)(packet.text)
            if (not verification or isinstance(verification,Conflict) or verification.message!=message
                    or verification.corrected
                    or (verification.method in (('P','U') if native and edits is None else ('A','G','E1','E2','E3')))!=packet.protected
                    or (verification.tentative and not short) or not packet.edits
                    or packet.text==text or words(text)==words(packet.text)):
                return response("Проверка чтения не прошла. Исходный текст сохранён.")
            if preserve:
                from .meaning_native import outside
                if len(outside(packet.edits, preserve, text=text)) != len(packet.edits):
                    return response("Не удалось сохранить выбранную фразу. Прежний вариант сохранён.")
            detail={
                "U":"Готово. Для чтения выберите тот же формат 16 бит. Можно менять порядок фраз и удалить одну из них.",
                "P":"Готово. Можно переписать одну фразу, сохранив границы предложений. Перечитайте текст.",
                "N":"Готово. Сообщение выдерживает часть замен слов. Проверьте формулировки.",
                "V":"Готово. Сообщение выдерживает часть замен слов. Проверьте формулировки.",
                "R":"Готово. Даже одна замена слова может стереть сообщение. Перечитайте текст.",
                "A":"Готово. Запись может выдержать правку внутри одного предложения. Перечитайте текст.",
                "F":"Готово. Сообщение проверено. Замена слова может его стереть. Перечитайте текст.",
                "G":"Готово. Запись может выдержать правку внутри одного предложения. Перечитайте текст.",
                "J":"Готово. Запись проверена. Переживает часть замен слов. Перечитайте текст.",
                "H":"Готово. Запись проверена и допускает часть замен слов. Перечитайте текст.",
                "E1":"Готово. Запись допускает замену одного слова. Перечитайте текст.",
                "E2":"Готово. Запись допускает замену двух слов. Перечитайте текст.",
                "E3":"Готово. Запись допускает замену трёх слов. Перечитайте текст.",
                "B":"Готово. Сообщение проверено, но при замене слова может потеряться. Перечитайте текст.",
                "C":"Знак записан с короткой проверкой. Изменение слова может его стереть. Перечитайте текст.",
                "D":"Готово. Часть слов можно менять без потери сообщения. Перечитайте текст.",
                "D-short":"Знак записан с короткой проверкой. Он выдерживает часть правок. Перечитайте текст.",
            }[{"K": "F", "L": "J"}.get(verification.method, verification.method)]
            # Scalar offsets and lengths let the sender compare versions locally.
            # No original fragments, payload or proposals are sent back.
            changes=[[e.start,e.end,len(e.text)] for e in sorted(packet.edits,key=lambda e:e.start)]
            if apply(text,packet.edits)!=packet.text:
                return response("Не удалось сверить изменения. Исходный текст сохранён.")
            if bag16 and packet.width == 40:
                detail = "Готово. Можно перемешать фразы и переписать или удалить одну из них. Для чтения выберите тот же формат 16 бит."
            if verification.method == "N" and len(packet.text) <= 30000:
                from .meaning_witness import certify
                proof=certify(packet.text)
                if proof and proof.substitutions:
                    pct = (100 * proof.same_substitutions) // proof.substitutions
                    detail = (f"Готово. Как минимум {pct}% одиночных замен слов другими словами из этого текста "
                              "сохраняют запись. Проверьте формулировки.")
            if verification.method == "P":
                from .meaning_burst import prepared
                if prepared(packet.text, message):
                    detail = "Готово. Можно переписать одну фразу. При её разделении программа попробует восстановить запись. Перечитайте текст."
            return response(detail,True,text=packet.text,protected=packet.protected,
                            short=verification.tentative,changes=changes,
                            canKeep=native and edits is None and not short and len(preserve) < 96)
        except CannotWrite as exc:
            return response(str(exc))
        except Exception:
            # Never include user text, model output or stack traces in responses or logs.
            return response("Не удалось обработать текст. Исходник остался без изменений.",status=503)
        finally:
            lock.release()

    async def stream(text,message,short,edits,preserve,bag16):
        # A non-persistent response keeps the client informed over slow links.
        # Only generic stages are reported, then the ordinary verified result.
        from .meaning_command import CommandEditor
        from .meaning_editor import Editor
        stopped=threading.Event()
        current=["Подготавливаю текст…"]
        def progress(stage):
            if stopped.is_set():raise CannotWrite("Запрос прерван.")
            current[0]=stage
        callback=progress if edits is not None or isinstance(writer,(Editor,CommandEditor)) else None
        task=asyncio.create_task(asyncio.to_thread(render,text,message,short,callback,edits,preserve,bag16))
        try:
            while not task.done():
                yield (json.dumps(dict(pending=current[0]),ensure_ascii=False)+"\n").encode()
                await asyncio.wait((task,),timeout=2.)
            yield task.result().body+b"\n"
        finally:
            stopped.set()

    @app.post("/api/{action}")
    async def operation(action: str, request: Request):
        if action not in ("hide","reveal","prompt"):
            return response("Нет такой операции.",status=404)
        required = {"text","message"} if action=="hide" else {"text"}
        try:
            data=json.loads(await request.body())
            limit=768
            short=hex64=hex32=bag16=False
            if native and action in ("hide","reveal") and isinstance(data,dict):
                bag16=data.pop("bag16",False)
                if type(bag16) is not bool:raise ValueError
            edits=None
            preserve=()
            if action=="hide" and isinstance(data,dict):
                if "proposals" in data:
                    raw=data.pop("proposals")
                    if not isinstance(raw,str):raise ValueError
                    edits=raw.encode("utf8")
                    if len(edits)>MAX_RESPONSE:
                        return response("Файл правок больше 1 МиБ.",status=413)
                short=data.pop("short",False)
                hex64=data.pop("hex64",False)
                hex32=data.pop("hex32",False)
                if "preserve" in data:
                    raw_ranges = data.pop("preserve")
                    if (
                        not native or edits is not None or short
                        or not isinstance(data.get("text"), str)
                        or type(raw_ranges) is not list or not 1 <= len(raw_ranges) <= 96
                    ):
                        raise ValueError
                    for bounds in raw_ranges:
                        if (
                            type(bounds) is not list or len(bounds) != 2
                            or any(type(n) is not int for n in bounds)
                            or not 0 <= bounds[0] < bounds[1] <= len(data["text"])
                        ):
                            raise ValueError
                    preserve = tuple(sorted(tuple(r) for r in raw_ranges))
                    if any(a[1] > b[0] for a, b in zip(preserve, preserve[1:])):
                        raise ValueError
                if bag16 and edits is not None:raise ValueError
                flags=(short,hex32,hex64,bag16)
                if (any(type(x) is not bool for x in flags) or sum(flags)>1
                        or (any(flags) and "max_bits" in data)):raise ValueError
                limit=data.pop("max_bits",768)
                if type(limit) is not int or limit not in (8,16,32,64,128,256,512,768):
                    raise ValueError
            if not isinstance(data,dict) or set(data)!=required:
                raise ValueError
            for value in data.values():
                if not isinstance(value,str):
                    raise ValueError
                value.encode("utf8")
        except (ValueError,TypeError,RecursionError):
            return response("Проверьте содержимое полей.",status=400)
        text=data["text"]
        if not text.strip() or not words(text):
            return response("Вставьте связный текст.")
        if len(text)>LIMIT:
            return response("Текст слишком длинный. Оставьте до 140 000 знаков.",status=413)
        if action=="prompt":
            try:
                request_text=await asyncio.to_thread(prompt,text)
            except InvalidInput as exc:
                return response(str(exc))
            return response("",True,prompt=request_text)
        if action=="reveal":
            recovered=await asyncio.to_thread(read16 if bag16 else reader,text)
            if isinstance(recovered,Conflict):
                return response("Найдены два разных сообщения. Нельзя надёжно выбрать одно. Проверьте копию текста.",
                                ambiguous=True)
            if not recovered:
                return response("Не удалось подтвердить сообщение. Возможно, текст изменили.")
            if recovered.tentative:
                return response("Найден возможный знак. Короткая проверка допускает случайные совпадения.",
                                possible=recovered.message,short=True)
            note = "Сообщение извлечено с коррекцией. Возможна ошибка." if recovered.corrected else "Сообщение извлечено."
            return response(note,True,message=recovered.message,corrected=recovered.corrected)
        message=data["message"]
        if bag16:
            if not re.fullmatch(r"[a-fA-F0-9]{4}",message):
                return response("Для записи без порядка нужны ровно 4 знака от 0 до 9 и от A до F.")
            message=message.lower()
        if hex32 and not re.fullmatch(r"[a-fA-F0-9]{8}",message):
            return response("Для 32 бит в HEX введите ровно 8 знаков от 0 до 9 и от A до F.")
        if hex64 and not re.fullmatch(r"[a-fA-F0-9]{16}",message):
            return response("Для 64 бит в HEX введите ровно 16 знаков от 0 до 9 и от A до F.")
        if len(message.encode("utf8"))*8>limit:
            return response(f"Сообщение превышает лимит в {limit} бит. Сократите его или увеличьте лимит.")
        ok,detail=preflight(text,message,short=short)
        if not ok:
            return response(detail)
        if request.headers.get("accept")=="application/x-ndjson":
            return StreamingResponse(stream(text,message,short,edits,preserve,bag16),media_type="application/x-ndjson",
                                     headers={"X-Accel-Buffering":"no"})
        return await asyncio.to_thread(render,text,message,short,None,edits,preserve,bag16)

    @app.get("/{old:path}")
    def redirect(old: str):
        if old.startswith("api/") or old.startswith("."):
            return response("Нет такой операции.",status=404)
        return RedirectResponse("/",status_code=307)

    return app


class ManualEditor:
    """Optional installation without local language models or remote calls."""

    def hide(self, text, message, *, short=False, progress=None):
        raise CannotWrite("Откройте «Варианты от своей модели» и загрузите ответ редактора.")


def main():
    import uvicorn
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--models",type=Path,help="Directory with the local prose editor resources")
    modes.add_argument("--manual",action="store_true",help="Allow reading and importing editor proposals without model files")
    modes.add_argument("--editor-command",nargs=argparse.REMAINDER,
                       help="Trusted local editor program and all its arguments. Put this option last.")
    parser.add_argument("--editor-timeout",type=float,help="Seconds for the local command (default and maximum 120)")
    parser.add_argument("--orbit-model",type=Path,help="Research only. Frozen S214 CTranslate2 directory")
    parser.add_argument("--orbit-tokenizer",type=Path,help="Research only. Directory with spiece.model")
    parser.add_argument("--port",type=int,default=3000)
    parser.add_argument("--host",default="127.0.0.1")
    args = parser.parse_args()
    if args.editor_timeout is not None and not args.editor_command:
        parser.error("--editor-timeout requires --editor-command")
    if args.manual:
        writer=ManualEditor()
    elif args.models is not None:
        from .meaning_editor import Editor
        writer=Editor(args.models)
        from .meaning_native import ready, warmup
        target=(lambda: warmup(args.models)) if ready(args.models) else writer.load
        threading.Thread(target=target,daemon=True).start()
    else:
        from .meaning_command import CommandEditor, WEB_TIMEOUT
        from .meaning_provider import InvalidInput
        timeout=WEB_TIMEOUT if args.editor_timeout is None else args.editor_timeout
        try:
            writer=CommandEditor(args.editor_command,timeout=timeout)
        except InvalidInput as exc:
            parser.error(str(exc))
    orbit=None
    if args.orbit_model or args.orbit_tokenizer:
        if not (args.models and args.orbit_model and args.orbit_tokenizer):
            parser.error("Use --models, --orbit-model and --orbit-tokenizer together.")
        orbit=(args.orbit_model,args.orbit_tokenizer)
    uvicorn.run(app_for(writer,orbit=orbit),host=args.host,port=args.port,
                access_log=False,log_level="warning")


if __name__=="__main__":
    main()
