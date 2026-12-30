"""A two-field, output-only prose reader and a local editor on one page."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import threading
from typing import Protocol

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

from .meaning_text import decode, valid_message, width_for, words, Encoded

STATIC = Path(__file__).with_name("studio")
LIMIT = 30_000
REQUEST_LIMIT = 256_000


class Writer(Protocol):
    def hide(self, text: str, message: str) -> Encoded | None: ...


class CannotWrite(Exception):
    """Only predetermined, public explanations belong in this exception."""


def response(detail, ok=False, status=200, **extra):
    return JSONResponse({"ok":ok,"detail":detail,**extra},status_code=status)


def preflight(text, message):
    if not text.strip() or not words(text):
        return False,"Вставьте связный текст."
    if len(text)>LIMIT:
        return False,"Текст слишком длинный. Оставьте до 30 000 знаков."
    if not valid_message(message):
        return False,"Введите сообщение длиной до 96 байт в UTF-8 без управляющих символов."
    size = width_for(message)
    count = len(words(text))
    if count < max(8,size//2):
        return False,"Для этого сообщения текст слишком короткий. Добавьте ещё несколько предложений."
    if count < 4*size:
        return True,"Текст короткий. Места для сообщения может не хватить."
    return True,""


def app_for(writer: Writer):
    app=FastAPI(openapi_url=None,docs_url=None,redoc_url=None)
    lock=threading.Lock()

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method=="POST":
            h=request.headers
            length=h.get("content-length","")
            if (h.get("x-wassermark")!="1" or h.get("sec-fetch-site")=="cross-site" or
                    h.get("content-type","").partition(";")[0].strip().lower()!="application/json"):
                return response("Запрос отклонён.",status=403)
            if not length.isascii() or not length.isdecimal() or len(length)>8 or int(length)>REQUEST_LIMIT:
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

    def render(text, message):
        if not lock.acquire(False):
            return response("Сейчас обрабатывается другой текст. Попробуйте чуть позже.",status=409)
        try:
            packet = writer.hide(text,message)
            if packet is None:
                return response("Для этого сообщения мало равноценных формулировок. Сократите сообщение или добавьте текст.")
            if len(packet.text)>LIMIT:
                return response("После правки текст слишком длинный. Немного сократите его.")
            verification=decode(packet.text)
            if (not verification or verification.message!=message or verification.corrected
                    or verification.protected!=packet.protected or not packet.edits):
                return response("Проверка чтения не прошла. Исходный текст сохранён.")
            detail="Готово. Сообщение проверено. Перечитайте изменённые фразы перед отправкой."
            if not packet.protected:
                detail="Готово. Сообщение проверено, но при замене слова может потеряться. Перечитайте текст."
            return response(detail,True,text=packet.text,protected=packet.protected)
        except CannotWrite as exc:
            return response(str(exc))
        except Exception:
            # Never include user text, model output or stack traces in responses or logs.
            return response("Не удалось обработать текст. Исходник остался без изменений.",status=503)
        finally:
            lock.release()

    @app.post("/api/{action}")
    async def operation(action: str, request: Request):
        if action not in ("hide","reveal"):
            return response("Нет такой операции.",status=404)
        required = {"text","message"} if action=="hide" else {"text"}
        try:
            data=json.loads(await request.body())
            limit=768
            if action=="hide" and isinstance(data,dict):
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
            return response("Текст слишком длинный. Оставьте до 30 000 знаков.")
        if action=="reveal":
            recovered=await asyncio.to_thread(decode,text)
            if not recovered:
                return response("Не удалось подтвердить сообщение. Возможно, текст изменили.")
            note = "Сообщение восстановлено с исправлением ошибки." if recovered.corrected else "Сообщение извлечено."
            return response(note,True,message=recovered.message,corrected=recovered.corrected)
        message=data["message"]
        if len(message.encode("utf8"))*8>limit:
            return response(f"Сообщение превышает лимит в {limit} бит. Сократите его или увеличьте лимит.")
        ok,detail=preflight(text,message)
        if not ok:
            return response(detail)
        return await asyncio.to_thread(render,text,message)

    @app.get("/{old:path}")
    def redirect(old: str):
        if old.startswith("api/") or old.startswith("."):
            return response("Нет такой операции.",status=404)
        return RedirectResponse("/",status_code=307)

    return app


def main():
    import uvicorn
    from .meaning_editor import Editor
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models",type=Path,required=True,help="Directory with the local prose editor resources")
    parser.add_argument("--port",type=int,default=3000)
    parser.add_argument("--host",default="127.0.0.1")
    args = parser.parse_args()
    writer=Editor(args.models)
    threading.Thread(target=writer.load,daemon=True).start()
    uvicorn.run(app_for(writer),host=args.host,port=args.port,
                access_log=False,log_level="warning")


if __name__=="__main__":
    main()
