"""Optional Playwright checks. Only the local preview is contacted."""
import argparse
import shutil

from playwright.sync_api import sync_playwright


def exercise(page, base, width):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.set_default_timeout(30000)
    page.goto(base + "/chat", wait_until="domcontentloaded")

    def ready(visible):
        page.wait_for_selector(visible, state="visible")
        assert page.evaluate("document.documentElement.scrollWidth") <= width
        assert not errors, errors

    def check(value):
        page.wait_for_function(
            "s => document.querySelector('#result .payload strong')?.textContent === s", arg=value)
        ready("#result .payload")

    def checked_click(selector):
        with page.expect_response(lambda r: r.url.endswith("/api/detect")) as response:
            page.click(selector)
        assert response.value.ok
        page.wait_for_function("() => !document.getElementById('verify').disabled")

    page.click("[data-kind=events]")
    ready("#event-form")
    page.click("#event-submit")
    ready(".msg .good")
    page.click(".msg .chip")
    check("парк")
    for action in ("change", "restore", "reverse", "restore"):
        checked_click(f"[data-edit={action}]")
        check("парк")

    page.click("nav [data-page=encode]")
    page.select_option("#data-format", "decimal")
    page.click("#build")
    ready("#output .good")
    page.click("#output .chip")
    check("18446744073709551615")

    page.click("nav [data-page=how]")
    page.click("a[href='/encode?profile=edit']")
    page.wait_for_function("() => document.getElementById('studio-source').value.length > 100")
    page.click("#build")
    ready("#output .good")
    page.click("#output .chip")
    check("18446744073709551615")

    page.click("nav [data-page=results]")
    page.click("#info a[href='/detector?example=numbers']")
    check("38296")
    checked_click("[data-cut=edited]")
    check("38296")
    page.select_option("#archive-choice", "s38-12-local8")
    check("255")
    checked_click("[data-cut=edited]")
    check("255")

    page.click("#archive-open")
    ready("#result .certificate")
    page.click("#position-map")
    ready(".word-map button")
    checked_click("[data-cut=stop45]")
    ready(".word-map button")
    page.select_option("#archive-choice", "ru-ar4-03-tracks")
    ready("#isolated-change")
    with page.expect_response(lambda r: r.url.endswith("/api/detect")):
        page.select_option("#isolated-change", "0")
    ready("#original-view")
    assert "трубы" in page.input_value("#inspect")
    page.click("#paper-open")
    check("2026")
    page.click('[data-paper="2"]')
    check("парк")

    # Returning to the chat preserves the previous mode, including on mobile.
    page.click("nav [data-page=chat]")
    page.click("#reset")
    if width <= 850:
        page.click("[data-mode=words]")
        page.click("[data-payload=data]")
        page.click("#open-settings")
    else:
        page.click("#modes input[value=words]")
        page.click("#payload-mode input[value=data]")
    page.select_option("#width", "8")
    page.fill("#word-number", "123")
    assert page.evaluate("settings()") == {"channel": "heads", "bits": 8, "number": 123}
    page.select_option("#width", "64")
    ready("#event-value")
    print(width, "px passed", flush=True)


def main(port, chromium):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=chromium, headless=True)
        for width, height in ((1152, 890), (390, 844), (320, 620)):
            page = browser.new_page(viewport={"width": width, "height": height})
            exercise(page, f"http://127.0.0.1:{port}", width)
            page.close()
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=3000)
    parser.add_argument("--chromium", default=shutil.which("chromium"))
    main(**vars(parser.parse_args()))
