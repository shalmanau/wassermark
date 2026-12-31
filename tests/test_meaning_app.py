"""Public surface contracts. No download or large model needed."""
import pytest
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient
from wassermark.meaning_app import app_for, preflight, LIMIT
from wassermark.meaning_text import Edit, encode
import re

HEADERS={"X-Wassermark":"1"}
EXAMPLE = " ".join(f"Участник номер {i} показал работу всем коллегам." for i in range(28))

class Writer:
    def hide(self,text,message):
        # Only the test writer has fixed alternatives. Real app loads its own editor.
        edits=[Edit(*found.span(),b) for a,b in (("Участник","Автор"),("показал","представил"))
               for found in re.finditer(a,text)]
        return encode(text,message,edits)


def test_one_tool_and_no_archived_surface():
    c=TestClient(app_for(Writer()))
    home=c.get("/")
    assert home.status_code==200
    assert home.text.count("<textarea ")==2 and "<input" not in home.text
    for name in ('main.js','main.css','mark.svg'):
        asset=c.get('/'+name)
        assert asset.status_code==200 and asset.headers['Cache-Control']=='no-store'
    assert all(w not in c.get('/main.js').text for w in ('localStorage','sessionStorage','indexedDB'))
    for old in ('/lab/summary.html','/chat','/lab/','/detector','/index.html','/results','/docs'):
        assert c.get(old).text==home.text
    assert c.get('/api/live').status_code==404
    assert c.post('/api/chat',headers=HEADERS,json={}).status_code==404


def test_reveal_accepts_only_visible_text_across_instances():
    c=TestClient(app_for(Writer()))
    payload=dict(text=EXAMPLE,message="Ж")
    out=c.post('/api/hide',json=payload,headers=HEADERS)
    assert out.status_code==200 and out.json()['ok']
    text=out.json()['text']
    assert text!=EXAMPLE and "message" not in out.json()
    class NoneAllowed:
        def hide(self,*args):raise AssertionError
    other=TestClient(app_for(NoneAllowed()))
    assert other.post('/api/reveal',json=payload,headers=HEADERS).status_code==400
    assert other.post('/api/reveal',json={'text':text,'original':EXAMPLE},headers=HEADERS).status_code==400
    changed=text.replace('номер','под номером',1)
    for value in (text,changed):
        read=other.post('/api/reveal',json={'text':value},headers=HEADERS)
        assert read.json()['message']=='Ж'
        assert read.headers['Cache-Control']=='no-store'
    assert not other.post('/api/reveal',json={'text':EXAMPLE},headers=HEADERS).json()['ok']


def test_reject_bad_inputs_and_unverified_result():
    c=TestClient(app_for(Writer()))
    payload=dict(text=EXAMPLE,message="Б")
    assert c.post('/api/hide',json=payload).status_code==403
    assert c.post('/api/hide',json=payload,headers={**HEADERS,'Sec-Fetch-Site':'cross-site'}).status_code==403
    assert c.post('/api/reveal',json={'text':'x'*260000},headers=HEADERS).status_code==413
    for obj in ({'text':99},['a'],{},dict(text='s',message=None),{'text':'s'}):
        assert c.post('/api/hide',headers=HEADERS,json=obj).status_code==400
    for text,key in [("два слова","h"),(EXAMPLE,""),(EXAMPLE,"я"*49),("x"*(LIMIT+1),"x")]:
        assert not preflight(text,key)[0]
        assert not c.post('/api/hide',headers=HEADERS,json=dict(text=text,message=key)).json()['ok']
    class WrongMessage:
        def hide(self,text,message):
            return Writer().hide(text,"x")
    other=TestClient(app_for(WrongMessage()))
    result=other.post('/api/hide',headers=HEADERS,json=payload).json()
    assert not result['ok'] and 'text' not in result


def test_description_and_draft_size_limit():
    c=TestClient(app_for(Writer()))
    home=c.get('/').text
    assert 'href="/about"' in home and 'id="limit"' in home
    article=c.get('/about',follow_redirects=False)
    assert article.status_code==200 and 'Над чем мы работаем' in article.text
    assert '<textarea' not in article.text and 'href="/"' in article.text
    def write(limit):
        return c.post('/api/hide',json=dict(text=EXAMPLE,message="Ж",max_bits=limit),headers=HEADERS)
    for value in (True, 16.0, '8', -1, 0, 12, 769, None, {}):
        assert write(value).status_code==400
    assert not write(8).json()['ok']
    packet=write(16).json()
    assert packet['ok']
    # Neither the declared maximum nor the message length is needed on input.
    assert c.post('/api/reveal',json=dict(text=packet['text']),headers=HEADERS).json()['message']=="Ж"


def test_hex_and_streaming():
    import json
    c=TestClient(app_for(Writer()),headers=HEADERS)
    for invalid in ('','0'*15,'h'*16,'0'*17,'0x12345678901234'):
        result=c.post('/api/hide',json=dict(text=EXAMPLE,message=invalid,hex64=True))
        assert not result.json()['ok'] and 'HEX' in result.json()['detail']
    for kwargs in (dict(hex64=1),dict(hex64=True,short=True),dict(hex64=True,max_bits=128)):
        assert c.post('/api/hide',json=dict(text=EXAMPLE,message='1'*16,**kwargs)).status_code==400
    result=c.post('/api/hide',json=dict(text=EXAMPLE,message='Ф'),headers={'Accept':'application/x-ndjson'})
    assert result.headers['content-type'].startswith('application/x-ndjson')
    lines=list(map(json.loads,result.text.splitlines()))
    assert lines[-1]['ok'] and 'message' not in lines[-1]
    assert all(list(line)==['pending'] for line in lines[:-1])
    assert c.post('/api/reveal',json=dict(text=lines[-1]['text'])).json()['message']=='Ф'


def test_module_launch_preserves_public_capacity_diagnostics(monkeypatch):
    # With python -m the web module is __main__, while the editor imports
    # package modules. The exception must have one identity in both paths.
    import runpy
    import uvicorn
    from wassermark import meaning_editor
    from wassermark.meaning_text import CannotWrite
    instances=[]
    class MockEditor:
        def __init__(self,path):pass
        def load(self):pass
        def hide(self,*args,**kwargs):
            raise CannotWrite("Для записи нужно 19 бит.")
    monkeypatch.setattr(meaning_editor,'Editor',MockEditor)
    monkeypatch.setattr(uvicorn,'run',lambda app,**kw:instances.append(app))
    monkeypatch.setattr('sys.argv',['meaning_app','--models','none'])
    monkeypatch.delitem(__import__('sys').modules,'wassermark.meaning_app',raising=False)
    runpy.run_module('wassermark.meaning_app',run_name='__main__')
    c=TestClient(instances[0])
    for streaming in (False,True):
        r=c.post('/api/hide',json=dict(text=EXAMPLE,message='h'),
                 headers={**HEADERS,**({'Accept':'application/x-ndjson'} if streaming else {})})
        assert r.status_code==200 and 'Для записи нужно 19 бит.' in r.text


def test_optional_approved_edits_supports_import_and_independent_read():
    import json
    from wassermark.meaning_provider import prompt
    class NoGenerator:
        def hide(self,*args,**kwargs):raise AssertionError
    c=TestClient(app_for(NoGenerator()),headers=HEADERS)
    source=' '.join(f'M{i} gave Q{i} a tour.' for i in range(90))
    proposals=json.dumps([dict(old=f'gave Q{i}',new=f'offered Q{i}') for i in range(90)])
    assert c.post('/api/prompt',json={'text':source}).json()['prompt']==prompt(source)
    args=dict(text=source,proposals=proposals,message='да')
    for action in ['prompt','reveal']:
        assert c.post('/api/'+action,json=args).status_code==400
    assert c.post('/api/hide',json=dict(args,max_bits=8)).json()['ok'] is False
    for headers in ({},{'Accept':'application/x-ndjson'}):
        r=c.post('/api/hide',json=dict(args,max_bits=32),headers=headers)
        outcome=json.loads(r.text.splitlines()[-1])
        assert r.status_code==200 and outcome['ok'] and 'message' not in outcome
        assert 'proposals' not in outcome and outcome['text']!=source
        cold=TestClient(app_for(NoGenerator()),headers=HEADERS)
        assert cold.post('/api/reveal',json=dict(text=outcome['text'])).json()['message']=='да'
    assert not c.post('/api/hide',json=dict(args,proposals='[]')).json()['ok']
    assert c.post('/api/hide',json=dict(args,proposals=['bad'])).status_code==400
    assert c.post('/api/hide',json=dict(args,proposals='x'*(1048576+1))).status_code==413
    assert c.post('/api/hide',json=dict(args,command='invalid')).status_code==400


def test_prompt_rejects_all_extra_fields_and_never_uses_payload():
    c=TestClient(app_for(Writer()),headers=HEADERS)
    for extra in [dict(message='x'),dict(short=False),dict(max_bits=8),dict(proposals='[]')]:
        assert c.post('/api/prompt',json=dict(text=EXAMPLE,**extra)).status_code==400
    assert not c.post('/api/prompt',json={'text':'Случайная «цитата'}).json()['ok']


def test_no_model_manual_mode_never_claims_to_generate_edits():
    from wassermark.meaning_app import ManualEditor
    c=TestClient(app_for(ManualEditor()),headers=HEADERS)
    q=c.post('/api/hide',json=dict(text=EXAMPLE,message='8'))
    assert q.status_code==200 and not q.json()['ok'] and 'своей модели' in q.json()['detail']
    assert c.post('/api/prompt',json=dict(text=EXAMPLE)).json()['ok']


def test_invisible_marks_alone_are_not_a_message():
    for value in ("  \n", "\u2800", "\u3164", "\ufe0f", "\u034f", " \u0301"):
        assert not preflight(EXAMPLE, value)[0]
    for value in ("ё", "е\u0308", "☀\ufe0f", "h", "0"):
        assert preflight(EXAMPLE, value)[0]


def test_sender_can_inspect_exact_edits_with_non_bmp_offsets():
    client=TestClient(app_for(Writer()),headers=HEADERS)
    source="🌿 Вступление. "+EXAMPLE
    out=client.post('/api/hide',json=dict(text=source,message='Ж')).json()
    assert out["ok"] and out["changes"]
    after=out["text"]
    a=b=0
    for start,end,n in out["changes"]:
        assert 0<=a<=start<end<=len(source)
        assert after[b:b+start-a]==source[a:start]
        b+=start-a
        assert (source[start:end],after[b:b+n]) in (
            ("Участник","Автор"),("показал","представил"))
        a,b=end,b+n
    assert source[a:]==after[b:]
    got=client.post('/api/reveal',json=dict(text=after)).json()
    assert got["message"]=="Ж" and "changes" not in got


def test_hex32_validates_only_on_writing():
    from wassermark.meaning_native import write, prepare
    class LocalWriter:
        def hide(self, text, message, **kwargs):
            bank = prepare(text,[Edit(*m.span(),'отправил') for m in re.finditer('послал',text)])
            return write(text,message,bank,protect=False)
    c=TestClient(app_for(LocalWriter()),headers=HEADERS)
    # Adjacent context must vary to provide independently readable choices.
    example=' '.join(f'Сотрудник {i} послал письмо номер {i}.' for i in range(90))
    assert 'value="hex32"' in c.get('/').text
    for invalid in ('','0'*7,'f'*9,'gggg0000','00fa 41f'):
        result=c.post('/api/hide',json=dict(text=example,message=invalid,hex32=True))
        assert not result.json()['ok'] and 'HEX' in result.json()['detail']
    for kw in (dict(hex32=1),dict(hex32=True,short=True),dict(hex32=True,hex64=True),
               dict(hex32=True,max_bits=32)):
        assert c.post('/api/hide',json=dict(text=example,message='f'*8,**kw)).status_code==400
    for value in ('0000beef','FFFFFFFF','Ec3f04a0'):
        out=c.post('/api/hide',json=dict(text=example,message=value,hex32=True)).json()
        assert out['ok'] and out['changes'] and 'message' not in out
        read=TestClient(app_for(Writer()),headers=HEADERS)
        assert read.post('/api/reveal',json=dict(text=out['text'])).json()['message']==value
        assert read.post('/api/reveal',json=dict(text=out['text'],hex32=True)).status_code==400
