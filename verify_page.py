from playwright.sync_api import sync_playwright
from pathlib import Path
import json
from PIL import Image

with sync_playwright() as pw:
    browser = pw.chromium.launch(
        headless=True,
        executable_path=(
            str(Path("visual/chromium").resolve())
            if Path("visual/chromium").is_file()
            else None
        ),
        args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
    )
    pg = browser.new_page(viewport={"width": 1330, "height": 920}, locale="ru-RU")
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(Path("Arithmetic-Lab.html").resolve().as_uri())
    assert pg.locator("#answer").inner_text() == "1000000000000", errors
    pg.screenshot(path="page.png")
    im = Image.open("page.png")
    im.resize((798, 552)).save("web.png")
    pg.locator("#s2").click()
    assert pg.locator("#answer").inner_text() == str(10**16 - 37)
    pg.locator("#s3").click()
    before = pg.locator("#answer").inner_text()
    assert before == str(9876543210123456789 * 9)
    pg.locator("#mix").check()
    assert pg.locator("#answer").inner_text() != before
    pg.locator("#mix").uncheck()
    pg.locator("#b").fill("15")
    pg.locator("form button").click()
    assert pg.locator("#alert").inner_text()
    pg.set_viewport_size(dict(width=390, height=844))
    pg.locator("#s1").click()
    assert pg.evaluate("document.documentElement.scrollWidth") <= 390
    pg.screenshot(path="narrow.png")
    pg.locator("#s4").click()
    assert pg.locator("#answer").inner_text() == str(
        int(pg.locator("#a").input_value()) + int(pg.locator("#b").input_value())
    )
    assert pg.evaluate("document.documentElement.scrollWidth") <= 390
    rows = [
        x for d in json.load(open("numbers/blank.json"))["runs"].values() for x in d["examples"]
    ]
    correct = pg.evaluate("rows=>rows.filter(([q,y])=>forward(...q).answer===y).length", rows)
    print(correct, "/", len(rows), errors, flush=True)
    assert not errors and correct == len(rows) == 228
    browser.close()
