"""Public browser bridge. Extraction receives only the submitted string."""
import json
from wassermark.meaning_native import checked_write
from wassermark.meaning_protocol import recover, Conflict
from wassermark.meaning_text import Edit, valid_message, words

def reveal(text):
    got = recover(text)
    if isinstance(got, Conflict):
        return {'error':'Есть несколько возможных сообщений. Достоверного чтения нет.'}
    if not got or got.tentative:
        return {'error':'Подтверждённое сообщение не найдено.'}
    return {'message':got.message}

def hide(document, message):
    if not valid_message(message) or len(message.encode()) > 4:
        return {'error':'Введите сообщение от 1 до 4 байт UTF-8.'}
    doc=json.loads(document)
    text=doc['text']
    bank=[Edit(**entry) for entry in doc['edits']]
    result=checked_write(text,message,bank)
    if not result or not result.edits or reveal(result.text).get('message')!=message:
        return {'error':'Не удалось записать и проверить это сообщение. Попробуйте более короткое.'}
    return {'text':result.text, 'changes':[[text[e.start:e.end],e.text] for e in sorted(result.edits,key=lambda x:x.start)]}

def run(action,text,message):
    return json.dumps(reveal(text) if action=='read' else hide(text,message),ensure_ascii=False)
