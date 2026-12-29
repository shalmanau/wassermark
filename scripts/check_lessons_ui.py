"""Round-trip two bytes across separate private sessions and remove one recognized name."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
from playwright.sync_api import sync_playwright


def run(url,width,browser,output=None):
    tab=browser.new_page(viewport={"width":width,"height":864})
    tab.set_default_timeout(12000)
    failures=[]
    tab.on("pageerror",lambda e:failures.append(str(e)))
    tab.on("response",lambda r:failures.append((r.status,r.url.split("?")[0])) if r.status>=400 else None)

    def verify(tag):
        assert not failures,failures
        assert tab.evaluate("document.documentElement.scrollWidth <= window.innerWidth+1"),tag
        if output:
            output.mkdir(exist_ok=True,parents=True)
            tab.screenshot(path=output/f"lesson-{width}-{tag}.png")

    for profile,lang in (("geography","ru"),("chemistry","en")):
        tab.goto(f"{url}/encode?profile={profile}",wait_until="domcontentloaded")
        assert tab.input_value("#profile")==profile and tab.is_hidden("#input-source")
        tab.select_option("#language",lang)
        tab.fill("#data-value","hu")
        tab.click("#build")
        tab.wait_for_selector("#output .drawing-edit")
        original=tab.inner_text("#output .output-text")
        assert "16 из 16" in tab.inner_text("#output .good")
        verify(profile+"-created")
        tab.click("#output .drawing-edit")
        tab.wait_for_selector("#result .payload")
        assert tab.inner_text("#result .payload strong")=="hu"
        assert "Не хватало названия" in tab.inner_text("#result")
        altered=tab.input_value("#inspect")
        assert original!=altered
        assert len(re.findall(r"\w+",original))==1+len(re.findall(r"\w+",altered))
        verify(profile+"-fixed")
        tab.goto(url+"/detector?example="+profile,wait_until="domcontentloaded")
        tab.wait_for_selector("#result .payload")
        assert tab.inner_text("#result .payload strong")=="hu"
        assert tab.input_value("#check-kind")=="auto"
        # No cookies or JS state from the writer. Lower case, no punctuation.
        other=browser.new_page(viewport={"width":width,"height":864})
        other.goto(url+"/detector",wait_until="domcontentloaded")
        other.fill("#inspect"," ".join(re.findall(r"[^\W_]+",altered.casefold())))
        other.wait_for_selector("#result .payload")
        assert other.input_value("#check-kind")=="auto"
        assert other.inner_text("#result .payload strong")=="hu"
        assert other.evaluate("document.documentElement.scrollWidth <= window.innerWidth+1")
        other.close()
    tab.goto(url+"/chat?study=events",wait_until="domcontentloaded")
    tab.select_option("#event-profile","geography")
    assert "16 бит" in tab.inner_text("#event-meter")
    assert "16 бит" in tab.inner_text("#welcome-title")
    tab.fill("#event-value","hu")
    verify("chat")
    tab.click("#event-submit")
    tab.wait_for_selector("#messages .drawing-edit")
    tab.click("#messages .drawing-edit")
    tab.wait_for_selector("#result .payload")
    assert tab.inner_text("#result .payload strong")=="hu"
    verify("chat-read")
    tab.goto(url+"/encode?profile=chemistry",wait_until="domcontentloaded")
    tab.select_option("#data-format","only")
    tab.check("#demo-key")
    tab.click("#build")
    tab.wait_for_selector("#output .good")
    tab.click("#output .chip")
    tab.wait_for_selector("#result .metrics")
    assert "без дополнительного сообщения" in tab.inner_text("#result")
    assert tab.input_value("#check-kind")=="demo"
    verify("only")
    tab.close()
    print("S69c, 16 bits and presence only OK",width,flush=True)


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
