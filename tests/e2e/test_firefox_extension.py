import json
import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
from PIL import Image, ImageDraw, ImageFont
from selenium import webdriver
from selenium.webdriver import ActionChains, Keys
from selenium.webdriver.common.by import By
from selenium.webdriver.remote.webelement import WebElement
from selenium.webdriver.support.ui import WebDriverWait

from manga_agent.agent import MangaTranslationAgent
from manga_agent.detector import ConnectedComponentDetector
from manga_agent.dictionary import JMdictLookup
from manga_agent.models import BoundingBox
from manga_agent.ocr import MockOcrEngine
from manga_agent.providers import LLMResponse, MockLLMProvider
from manga_agent.server import create_server
from manga_agent.storage import Storage

FIXTURE = Path(__file__).with_name("fixtures") / "reader.html"
EXTENSION = Path(__file__).resolve().parents[2] / "extension"
PAGE_SIZE = (720, 960)
DIALOGUE = (
    (BoundingBox(400, 57, 220, 135), "急いで！", "Hurry!"),
    (BoundingBox(84, 475, 246, 140), "待って！", "Wait for me!"),
)
OVERLAY = (By.CSS_SELECTOR, ".mta-bubble-overlay")
ERROR_BADGE = (By.CSS_SELECTOR, ".mta-error")


def draw_manga_page(path: Path) -> None:
    font_path = subprocess.check_output(
        ["fc-match", "-f", "%{file}", "sans-serif:lang=ja"], text=True,
    )
    font = ImageFont.truetype(font_path, 38)
    page = Image.new("RGB", PAGE_SIZE, "#d3d3d3")
    draw = ImageDraw.Draw(page)

    # Two inked panels over a gray gutter keep the bubble regions enclosed.
    for top, bottom in ((20, 425), (445, 940)):
        draw.rectangle((20, top, 699, bottom), fill="#969696", outline="#202020", width=5)
        draw.polygon(
            [(25, bottom - 5), (25, top + 245), (204, top + 115),
             (342, top + 256), (488, top + 180), (694, top + 288), (694, bottom - 5)],
            fill="#5a5a5a",
        )
        draw.polygon(
            [(25, bottom - 55), (385, bottom - 105), (694, bottom - 70),
             (694, bottom - 5), (25, bottom - 5)],
            fill="#383838",
        )

    for x, y in ((220, 260), (470, 740)):
        draw.ellipse((x - 29, y - 29, x + 29, y + 29), fill="#242424")
        draw.polygon(
            [(x - 24, y + 24), (x + 30, y + 24), (x + 48, y + 103),
             (x - 41, y + 103)], fill="#242424",
        )
        draw.line((x - 19, y + 96, x - 46, y + 143), fill="#242424", width=18)
        draw.line((x + 23, y + 96, x + 54, y + 143), fill="#242424", width=18)

    for box, japanese, _ in DIALOGUE:
        draw.rounded_rectangle(
            (box.x - 3, box.y - 3, box.right + 2, box.bottom + 2),
            radius=5, fill="#202020",
        )
        draw.rounded_rectangle(
            (box.x, box.y, box.right - 1, box.bottom - 1),
            radius=2, fill="white",
        )
        draw.text(box.center(), japanese, font=font, fill="#202020", anchor="mm")

    page.save(path)


@contextmanager
def serve(server: ThreadingHTTPServer) -> Iterator[str]:
    with server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def reader(tmp_path: Path) -> Iterator[str]:
    translations = [
        {"bubble_id": f"b{index}", "text": english}
        for index, (_, _, english) in enumerate(DIALOGUE, 1)
    ]
    provider = MockLLMProvider([LLMResponse(json.dumps({"translations": translations}))])
    ocr = MockOcrEngine({
        f"b{index}": (japanese, 0.99)
        for index, (_, japanese, _) in enumerate(DIALOGUE, 1)
    })
    web_root = tmp_path / "reader"
    web_root.mkdir()
    draw_manga_page(web_root / "manga-page.png")
    handler = partial(SimpleHTTPRequestHandler, directory=web_root)

    with Storage(tmp_path / "state.sqlite3") as storage:
        agent = MangaTranslationAgent(
            provider, storage, ConnectedComponentDetector(), ocr, JMdictLookup(),
        )
        with serve(create_server(agent, port=0)) as backend_origin:
            (web_root / "reader.html").write_text(
                FIXTURE.read_text(encoding="utf-8").replace("__BACKEND_ORIGIN__", backend_origin),
                encoding="utf-8",
            )
            with serve(ThreadingHTTPServer(("127.0.0.1", 0), handler)) as origin:
                yield f"{origin}/reader.html"


@pytest.fixture
def firefox(monkeypatch: pytest.MonkeyPatch) -> Iterator[webdriver.Firefox]:
    # Selenium Manager must resolve an installed or cached driver offline.
    monkeypatch.setenv("SE_OFFLINE", "true")
    monkeypatch.setenv("SE_AVOID_STATS", "true")
    options = webdriver.FirefoxOptions()
    options.binary_location = "/usr/bin/firefox"
    options.add_argument("-headless")
    options.enable_bidi = True
    options.set_preference("network.captive-portal-service.enabled", False)
    options.set_preference("network.connectivity-service.enabled", False)
    options.set_preference("network.proxy.type", 1)
    # Only loopback URLs bypass the dummy proxy.
    options.set_preference("network.proxy.http", "127.0.0.1")
    options.set_preference("network.proxy.http_port", 1)
    options.set_preference("network.proxy.ssl", "127.0.0.1")
    options.set_preference("network.proxy.ssl_port", 1)
    options.set_preference("network.proxy.no_proxies_on", "127.0.0.1")
    with webdriver.Firefox(options=options) as driver:
        driver.set_window_size(1000, 830)
        yield driver


# Task 9 specifies the temporary add-on API, which newer Selenium deprecates.
@pytest.mark.filterwarnings("ignore:install_addon is deprecated:DeprecationWarning")
def test_real_firefox_loads_extension_translates_aligns_and_toggles(
    firefox: webdriver.Firefox, reader: str, tmp_path: Path,
) -> None:
    console_errors: list[str] = []

    def record_console_error(entry) -> None:
        if entry.level == "error":
            console_errors.append(entry.text)

    firefox.script.add_console_message_handler(record_console_error)
    firefox.script.add_javascript_error_handler(lambda entry: console_errors.append(entry.text))
    assert firefox.install_addon(str(EXTENSION), temporary=True) == "manga-translator-agent@local"
    firefox.get(reader)
    wait = WebDriverWait(firefox, 15)

    def translated_overlays(driver: webdriver.Firefox) -> list[WebElement] | bool:
        assert not console_errors, "\n".join(console_errors)
        for badge in driver.find_elements(*ERROR_BADGE):
            assert not badge.is_displayed(), badge.text
        overlays = driver.find_elements(*OVERLAY)
        return overlays if len(overlays) == len(DIALOGUE) and all(
            overlay.is_displayed() for overlay in overlays
        ) else False

    overlays = wait.until(translated_overlays, "Expected both English speech bubbles")
    image = firefox.find_element(By.ID, "manga-page")
    assert (image.get_property("naturalWidth"), image.get_property("naturalHeight")) == PAGE_SIZE
    image_rect = image.rect
    scale_x = image_rect["width"] / PAGE_SIZE[0]
    scale_y = image_rect["height"] / PAGE_SIZE[1]
    assert 0 < scale_x < 1 and 0 < scale_y < 1

    for overlay, (box, _, english) in zip(overlays, DIALOGUE, strict=True):
        assert " ".join(overlay.text.split()) == english
        expected = {
            "x": image_rect["x"] + box.x * scale_x,
            "y": image_rect["y"] + box.y * scale_y,
            "width": box.width * scale_x,
            "height": box.height * scale_y,
        }
        assert overlay.rect == pytest.approx(expected, abs=6)

    screenshot_dir = Path(os.environ.get("MANGA_E2E_SCREENSHOT_DIR") or tmp_path)
    screenshot_dir.mkdir(parents=True, exist_ok=True)
    assert firefox.save_screenshot(str(screenshot_dir / "e2e_translated.png"))

    original_src = image.get_property("currentSrc")
    ActionChains(firefox).key_down(Keys.ALT).send_keys("t").key_up(Keys.ALT).perform()
    wait.until(lambda _: all(not overlay.is_displayed() for overlay in overlays))
    assert image.is_displayed() and image.get_property("currentSrc") == original_src
    assert firefox.save_screenshot(str(screenshot_dir / "e2e_original_toggled.png"))

    ActionChains(firefox).key_down(Keys.ALT).send_keys("t").key_up(Keys.ALT).perform()
    restored = wait.until(translated_overlays, "Expected English overlays after the second Alt+T")
    assert [" ".join(overlay.text.split()) for overlay in restored] == [
        english for _, _, english in DIALOGUE
    ]
    assert not console_errors, "\n".join(console_errors)
