"""Verify the S64c+ UI through local HTTP. The detector must work without the chat."""
from __future__ import annotations

import argparse
from pathlib import Path
from playwright.sync_api import sync_playwright


def run(url,width,browser,output=None):
    tab=browser.new_page(viewport={"width":width,"height":864})
    tab.set_default_timeout(12000)
    failures=[]
    tab.on("pageerror",lambda e:failures.append(str(e)))
    tab.on("response",lambda r:failures.append((r.status,r.url.split("?")[0])) if r.status>=400 else None)

    def verify():
        assert not failures,failures
        assert tab.evaluate("document.documentElement.scrollWidth <= window.innerWidth+1")

    def snapshot(name,selector=None):
        verify()
        if output:
            output.mkdir(exist_ok=True,parents=True)
            dest=output/f"draw-{width}-{name}.png"
            if selector:
                tab.locator(selector).screenshot(path=dest)
            else:
                tab.screenshot(path=dest)

    for profile,lang in (("panel","ru"),("trail","en")):
        tab.goto(f"{url}/encode?profile={profile}",wait_until="domcontentloaded")
        tab.select_option("#language",lang)
        tab.fill("#data-value","парк")
        tab.click("#build")
        tab.wait_for_selector("#output .drawing-edit")
        original=tab.inner_text("#output .output-text")
        assert "64 из 64" in tab.inner_text("#output .good")
        tab.click("#output .show-board summary")
        tab.wait_for_selector("#output .reading-board svg")
        snapshot(profile+"-created")
        tab.click("#output .drawing-edit")
        tab.wait_for_selector("#result .word-fix")
        assert tab.inner_text("#result .payload strong")=="парк"
        altered=tab.input_value("#inspect")
        assert original!=altered
        assert sum(a!=b for a,b in zip(original.split(),altered.split(),strict=True))==1
        assert "7 · цвет" in tab.inner_text("#result .word-fix")
        assert tab.locator("#result .reading-board li").count()==16
        snapshot(profile+"-verified","#result")
        # No cookies or JS state from the writer.
        check=browser.new_page(viewport={"width":width,"height":864})
        check.goto(url+"/detector",wait_until="domcontentloaded")
        check.fill("#inspect",altered)
        check.wait_for_selector("#result .word-fix")
        assert check.input_value("#check-kind")=="auto"
        assert check.inner_text("#result .payload strong")=="парк"
        check.fill("#inspect","")
        check.wait_for_selector("#result .word-fix",state="detached")
        from wassermark.panel64 import panel
        edited=original
        colours=[h for h in panel.find(original) if h.role==1]
        for hit in (colours[9],colours[5]):
            edited=edited[:hit.start]+edited[hit.end:]
        check.fill("#inspect",edited)
        check.wait_for_selector("#result .word-fix")
        assert check.inner_text("#result .payload strong")=="парк"
        body=check.inner_text("#result")
        assert "undefined" not in body and "Восстановлен" in body
        assert check.evaluate("document.documentElement.scrollWidth <= window.innerWidth+1")
        check.close()
    tab.goto(url+"/chat?study=events",wait_until="domcontentloaded")
    tab.select_option("#event-profile","panel")
    tab.fill("#event-value","hu")
    snapshot("chat")
    tab.click("#event-submit")
    tab.wait_for_selector("#messages .drawing-edit")
    tab.click("#messages .drawing-edit")
    tab.wait_for_selector("#result .word-fix")
    assert tab.inner_text("#result .payload strong")=="hu"
    verify()
    tab.goto(url+"/detector?example=panel",wait_until="domcontentloaded")
    tab.wait_for_selector("#result .word-fix")
    assert tab.inner_text("#result .payload strong")=="парк"
    verify()
    tab.close()
    print("S64c+ drawings, one substitution and two removals OK",width,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--url",default="http://127.0.0.1:3000")
    cli.add_argument("--chromium",default="/usr/bin/chromium")
    cli.add_argument("--output",type=Path)
    opt=cli.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=opt.chromium,headless=True,args=["--no-sandbox","--disable-dev-shm-usage"])
        for n in (1160,390,320):
            run(opt.url,n,browser,opt.output)
        browser.close()
