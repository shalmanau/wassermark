"""Optional offline UI smoke test with Playwright and local Chromium."""

import argparse
from pathlib import Path
import shutil

from playwright.sync_api import sync_playwright


def smoke(chromium, screenshots, root=None):
    html = (root or Path(__file__).resolve().parents[2] / "docs") / "demo.html"
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=chromium)
        page = browser.new_page(viewport={"width": 1140, "height": 940}, offline=True)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        # Serve the local static bundle through Playwright's in-memory route.
        # Neither browser networking nor access to file:// is required.
        origin = "https://demo.invalid/"
        files = [html, *(html.parent / "demo").glob("*")]
        assets = {origin + f.relative_to(html.parent).as_posix(): f for f in files if f.is_file()}

        def serve(route):
            path = assets.get(route.request.url)
            if path:
                route.fulfill(path=path)
            else:
                errors.append(route.request.url)
                route.abort()

        page.route("**/*", serve)
        page.goto(origin + html.name)
        page.wait_for_selector("#items li", timeout=8_000)
        assert page.locator("#items li").count() == 12
        assert page.locator("#h8.hit").count() == 1
        assert page.locator("#h1.hit").count() == 0
        assert page.locator("#h5.hit").count() == 0
        assert page.locator("#heat button").count() == 144
        assert page.locator("#heat button.diag").count() == 12
        assert page.locator("#h8 .p").inner_text().startswith("p ≈ 4,7")
        page.locator("#signalmap summary").click()
        for width in (1140, 390, 320):
            page.set_viewport_size({"width": width, "height": 940})
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            if screenshots:
                screenshots.mkdir(exist_ok=True, parents=True)
                page.screenshot(path=screenshots / f"demo-{width}.png")
        page.set_viewport_size({"width": 1140, "height": 940})

        def click(selector):
            page.locator(selector).click(timeout=4_000)
            assert not page.locator("#error").is_visible()

        def sentences():
            return page.locator("#items li span").all_text_contents()

        original = sentences()
        page.locator("#heat button").first.press("ArrowRight")
        assert "место 2" in page.locator("#contribution").inner_text()
        assert page.locator("#snippet").inner_text() == original[0]
        page.locator("#heat button").nth(1).press("ArrowDown")
        assert page.locator("#snippet").inner_text() == original[1]
        click("#signalmap summary")
        click('[data-variant="ru"]')
        click("#drop")
        assert page.locator("#heat button").count() == 81
        assert page.locator("#h8.hit").count() == 1
        assert "0,00025" in page.locator("#h8 .p").inner_text()
        click('[data-variant="para"]')
        assert page.locator("#h8.hit").count() == 1
        page.select_option("#alpha", "0.001")
        assert page.locator("#h8.hit").count() == 0
        click("#reset")
        click("[data-mark=h5]")
        assert page.locator("#h5 .p").inner_text() == "p = 0,0001"
        page.select_option("#alpha", "0.001")
        for code in ("ru", "be", "para"):
            click(f'[data-variant="{code}"]')
            assert page.locator("#h5.hit").count() == 1
        page.locator("#items select").first.select_option("1")
        assert page.locator("#items li span").first.get_attribute("lang") == "ru"
        click("#drop")
        assert len(sentences()) == 9
        click("#swap")
        before_mix = sentences()
        click("#mix")
        assert before_mix != sentences()
        click("#undo")
        assert before_mix == sentences()
        click("#reset")
        assert sentences() == original
        click("#items li:first-child [id^=down-]")
        assert sentences()[:2] == original[:2][::-1]
        click("#undo")
        rows = page.locator("#items li")
        rows.first.drag_to(rows.nth(2), timeout=5_000)
        assert sentences()[:3] == [original[1], original[2], original[0]]
        click("[data-mark=h1]")
        assert set(sentences()) == set(original)
        assert page.locator("#h1.hit").count() == 1
        assert page.locator("#pairs").text_content() == "0 из 66"
        click("[data-mark=original]")
        assert set(sentences()) == set(original)
        for _ in range(10):
            click("#items li:first-child [id^=remove-]")
        assert len(sentences()) == 2
        for selector in ("#drop", "#swap", "#items li:first-child [id^=remove-]"):
            assert page.locator(selector).is_disabled()
        click("#reset")
        assert sentences() == original
        assert not errors, errors
        print("Offline browser checks passed on", browser.version)
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chromium", default=shutil.which("chromium"))
    parser.add_argument("--screenshots", type=Path)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    smoke(args.chromium, args.screenshots, args.root)
