"""Playwright smoke test against an already-running local studio (no cloud calls)."""
import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright


def exercise(browser, url, examples, width, screens):
    context=browser.new_context(viewport=dict(width=width,height=814),
                               permissions=['clipboard-read','clipboard-write'])
    context.route('**/*',lambda r:r.continue_() if r.request.url.startswith(url+'/') else r.abort())
    p=context.new_page()
    p.set_default_timeout(12000)
    issues=[]
    requests=[]
    p.on('pageerror',lambda e:issues.append(str(e)))
    p.on('request',lambda r:requests.append((r.url,r.post_data_json)) if r.method=='POST' else None)
    def photo(name):
        assert p.evaluate('document.documentElement.scrollWidth')<=width
        if screens:
            p.screenshot(path=str(screens/f'{name}-{width}.png'),full_page=False)
    def reveal():
        with p.expect_response('**/api/reveal'):
            p.click('#read')
        p.wait_for_selector('#status[data-kind=ok]')
        assert set(requests[-1][1])=={'text'}
    def click_import(raw):
        if not p.locator('#variants').evaluate('e=>e.open'):p.click('#editor-summary')
        p.evaluate('s=>navigator.clipboard.writeText(s)',raw)
        p.click('#paste-edits')
    a=examples/'01-short'
    b=examples/'02-review'
    n='036cf7c6aea61b1f'
    p.goto(url+'/',wait_until='networkidle')
    assert p.locator('textarea').count()==2
    photo('empty')
    p.fill('#text',(a/'marked.txt').read_text())
    for bad in ['     ','\ufe0f','\u2800']:
        p.fill('#message',bad)
        assert not p.is_enabled('#write') and p.get_attribute('#message','aria-invalid')=='true'
    p.fill('#message','мой черновик')
    assert not requests
    reveal()
    assert p.input_value('#message')=='мой черновик' and '«h»' in p.inner_text('#status')
    p.fill('#message','')
    reveal()
    assert p.input_value('#message')=='h' and not p.is_enabled('#write')
    p.fill('#text',(b/'source.txt').read_text())
    assert p.input_value('#message')==''
    p.select_option('#limit','hex')
    p.fill('#message',n)
    p.click('#editor-summary')
    p.click('#prompt')
    p.locator('#editor-note').filter(has_text='скопирован').wait_for()
    assert n not in p.evaluate('navigator.clipboard.readText()') and set(requests[-1][1])=={'text'}
    with p.expect_file_chooser() as fc:p.click('#file-edits')
    fc.value.set_files(b/'edits.json')
    p.locator('#editor-summary').filter(has_text='Загружено').wait_for()
    photo('before')
    click_import('[]')
    p.locator('#editor-note').filter(has_text='не предложила').wait_for()
    assert not p.is_visible('#clear-edits') and 'сброшен' in p.inner_text('#status')
    click_import('[{"kind":"model","start":1,"end":10,"text":"name"}]')
    p.locator('#editor-note').filter(has_text='old').wait_for()
    assert not p.is_visible('#clear-edits')
    click_import((a/'edits.json').read_text())
    p.locator('#editor-note').filter(has_text='Не нашёл').wait_for()
    click_import('```json\n'+(b/'edits.json').read_text()+'\n```')
    p.locator('#editor-summary').filter(has_text='Загружено').wait_for()
    p.click('#about')
    p.wait_for_url(url+'/about')
    photo('about')
    p.click('main.about header a:last-child')
    p.wait_for_url(url+'/')
    assert p.input_value('#message')==n and p.input_value('#limit')=='hex'
    assert p.is_visible('#clear-edits')
    p.click('#write')
    p.wait_for_selector('#status[data-kind=ok]',timeout=50000)
    assert 'proposals' in requests[-1][1] and requests[-1][1]['hex64']
    assert p.input_value('#message')=='' and p.input_value('#text')!=(b/'source.txt').read_text()
    p.click('#compare-summary')
    assert p.locator('#changes del').count()==p.locator('#changes ins').count()>0
    p.locator('#compare-summary').evaluate('e=>e.scrollIntoView()')
    photo('compare')
    reveal()
    assert p.input_value('#message')==n and not p.is_enabled('#write')
    p.fill('#message','1'*16)
    assert 'стрелкой' in p.inner_text('#status') and not p.is_enabled('#write')
    p.click('#undo')
    assert p.input_value('#message')=='1'*16
    assert 'Загружено' in p.inner_text('#editor-summary') and p.is_enabled('#write')
    assert not p.is_visible('#compare')
    p.click('#undo')
    assert p.is_visible('#compare')
    p.fill('#message','')
    p.select_option('#limit','0')
    p.fill('#text',(b/'edited.txt').read_text())
    reveal()
    assert p.input_value('#message')=='да'
    p.fill('#text',(b/'number.txt').read_text())
    reveal()
    assert p.input_value('#message')==n and '64 бита' in p.inner_text('#status')
    assert not issues,issues
    print(width,'ok',len(requests),'requests',flush=True)
    context.close()


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('examples',type=Path)
    cli.add_argument('--port',type=int,default=3000)
    cli.add_argument('--screens',type=Path)
    cli.add_argument('--chromium',default='/usr/bin/chromium')
    args=cli.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=args.chromium,headless=True)
        for width in (1120,390,360,320):
            exercise(browser,f'http://127.0.0.1:{args.port}',args.examples,width,args.screens)
        browser.close()
