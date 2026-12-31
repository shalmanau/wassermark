"""Reproduce the selection with the public example, including a stale review."""
from pathlib import Path
import json
import argparse
from playwright.sync_api import sync_playwright

HERE=Path(__file__).parent
def run(browser, url, examples, reviewed, width):
    a=examples/'02-review'
    b=reviewed/'16-long'
    manifest=json.loads((HERE/'result.json').read_text())
    indices=manifest['approved']['wiki-4627809']
    full=(a/'edits.json').read_text()
    expected=json.loads((b/'edits.json').read_text())
    source=(a/'source.txt').read_text()
    assert source==(b/'source.txt').read_text()
    context=browser.new_context(viewport=dict(width=width,height=803),permissions=['clipboard-write','clipboard-read'])
    context.route('**/*',lambda r:r.continue_() if r.request.url.startswith(url+'/') else r.abort())
    p=context.new_page()
    p.set_default_timeout(12000)
    sent=[]
    errors=[]
    p.on('pageerror',lambda e:errors.append(str(e)))
    p.on('request',lambda r:sent.append(r.post_data_json) if r.method=='POST' else None)
    p.goto(url+'/')
    p.fill('#text',source)
    p.fill('#message','private before review')
    p.click('#editor-summary')
    assert not p.is_visible('#review-edits')
    def send(s):
        p.evaluate('s=>navigator.clipboard.writeText(s)',s)
        p.click('#paste-edits')
    def prompt():
        send(full)
        p.locator('#editor-summary').filter(has_text='Загружено').wait_for()
        p.click('#review-edits')
        p.locator('#editor-note').filter(has_text='скопирован').wait_for()
        q=p.evaluate('navigator.clipboard.readText()')
        assert 'private before review' not in q
        data=json.loads(q.splitlines()[-1])
        assert set(data)=={'source','choices'} and data['source']==source
        assert len(data['choices'])==len(json.loads(full))
        assert not sent
        return json.loads(q.splitlines()[-2])['review']
    tag=prompt()
    send(json.dumps({'review':'previous','keep':[10]}))
    p.locator('#editor-note').filter(has_text='сверить').wait_for()
    assert not p.is_visible('#clear-edits')
    new=prompt()
    assert new!=tag
    send(json.dumps({'review':new,'keep':[i+1 for i in reversed(indices)]}))
    p.locator('#editor-summary').filter(has_text='после проверки').wait_for()
    assert not sent
    assert not p.is_visible('#review-edits')
    assert p.evaluate('document.documentElement.scrollWidth')<=width
    p.fill('#message','да')
    p.click('#write')
    p.wait_for_selector('#status[data-kind=ok]')
    assert len(sent)==1
    assert [{'occurrence':1,**r} for r in json.loads(sent[0]['proposals'])]==expected
    result=p.input_value('#text')
    normalize=lambda s:s.replace('\u00a0',' ').replace('\u202f',' ').replace('\t',' ')
    assert normalize(result)==normalize((b/'da.txt').read_text())
    p.click('#read')
    p.wait_for_selector('#status[data-kind=ok]')
    assert sent[-1]=={'text':result} and p.input_value('#message')=='да'
    p.fill('#text',(a/'number.txt').read_text())
    p.select_option('#limit','letter')
    p.click('#read')
    p.wait_for_selector('#status[data-kind=ok]')
    assert p.input_value('#limit')=='0' and p.get_attribute('#message','aria-invalid')=='false'
    assert not errors,errors
    print(width,len(indices),p.input_value('#message'),'ok',flush=True)
    context.close()


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('examples',type=Path)
    cli.add_argument('reviewed',type=Path)
    cli.add_argument('--port',type=int,default=3000)
    args=cli.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path='/usr/bin/chromium')
        for w in [1100,360,320]:
            run(browser,f'http://127.0.0.1:{args.port}',args.examples,args.reviewed,w)
        browser.close()
