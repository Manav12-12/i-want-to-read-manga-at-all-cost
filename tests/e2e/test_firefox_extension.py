import json
import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from urllib.request import ProxyHandler, Request, build_opener

import pytest
from PIL import Image, ImageDraw, ImageFont
from selenium import webdriver
from selenium.webdriver import ActionChains, Keys
from selenium.webdriver.common.by import By
from selenium.webdriver.remote.webelement import WebElement
from selenium.webdriver.support.ui import WebDriverWait

from manga_agent.agent import AgentConfig, MangaTranslationAgent
from manga_agent.detector import ConnectedComponentDetector
from manga_agent.dictionary import JMdictLookup
from manga_agent.models import BoundingBox, PageTranslationResult
from manga_agent.ocr import MockOcrEngine
from manga_agent.providers import LLMResponse, MockLLMProvider
from manga_agent.server import create_server
from manga_agent.storage import Storage

FIXTURE = Path(__file__).with_name("fixtures") / "reader.html"
EXTENSION = Path(__file__).resolve().parents[2] / "extension"
PAGE_SIZE = (720, 960)
NEXT_PAGE_SIZE = (720, 980)
DIALOGUE = (
    (BoundingBox(400, 57, 220, 135), "急いで！", "Hurry!"),
    (BoundingBox(84, 475, 246, 140), "待って！", "Wait for me!"),
)
OVERLAY = (By.CSS_SELECTOR, ".mta-bubble-overlay")
ERROR_BADGE = (By.CSS_SELECTOR, ".mta-error")


def draw_manga_page(path: Path, size: tuple[int, int] = PAGE_SIZE) -> None:
    font_path = subprocess.check_output(
        ["fc-match", "-f", "%{file}", "sans-serif:lang=ja"], text=True,
    )
    font = ImageFont.truetype(font_path, 38)
    page = Image.new("RGB", size, "#d3d3d3")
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

    figures = ((220, 260), (470, 740)) if size == PAGE_SIZE else ((270, 280), (410, 760))
    for x, y in figures:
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
def reader(tmp_path: Path, request: pytest.FixtureRequest) -> Iterator[tuple[str, Queue[PageTranslationResult]]]:
    translations = [
        {"bubble_id": f"b{index}", "text": english}
        for index, (_, _, english) in enumerate(DIALOGUE, 1)
    ]
    incomplete_first = getattr(request, "param", False)
    scripted = [LLMResponse(json.dumps({"translations": translations[:1]}))] if incomplete_first else []
    provider = MockLLMProvider(
        scripted, default_response=LLMResponse(json.dumps({"translations": translations})),
    )
    ocr = MockOcrEngine({
        f"b{index}": (japanese, 0.99)
        for index, (_, japanese, _) in enumerate(DIALOGUE, 1)
    })
    web_root = tmp_path / "reader"
    web_root.mkdir()
    draw_manga_page(web_root / "manga-page.png")
    image_root = tmp_path / "images"
    image_root.mkdir()
    next_page = image_root / "manga-page-2.png"
    draw_manga_page(next_page, NEXT_PAGE_SIZE)
    handler = partial(SimpleHTTPRequestHandler, directory=web_root)
    # The image server serves files without adding CORS headers.
    image_handler = partial(SimpleHTTPRequestHandler, directory=image_root)

    translated: Queue[PageTranslationResult] = Queue()

    class RecordingStorage(Storage):
        def put_cached_translation(self, result: PageTranslationResult) -> None:
            super().put_cached_translation(result)
            translated.put(result)

    with RecordingStorage(tmp_path / "state.sqlite3") as storage:
        agent = MangaTranslationAgent(
            provider, storage, ConnectedComponentDetector(), ocr, JMdictLookup(),
            config=AgentConfig(max_steps=1) if incomplete_first else None,
        )
        with (
            serve(create_server(agent, port=0)) as backend_origin,
            serve(ThreadingHTTPServer(("127.0.0.1", 0), image_handler)) as image_origin,
        ):
            (web_root / "reader.html").write_text(
                FIXTURE.read_text(encoding="utf-8")
                .replace("__BACKEND_ORIGIN__", backend_origin)
                .replace("__IMAGE_ORIGIN__", image_origin),
                encoding="utf-8",
            )
            with serve(ThreadingHTTPServer(("127.0.0.1", 0), handler)) as origin:
                request = Request(f"{image_origin}/{next_page.name}", headers={"Origin": origin})
                with build_opener(ProxyHandler({})).open(request, timeout=5) as response:
                    assert "Access-Control-Allow-Origin" not in response.headers
                yield f"{origin}/reader.html", translated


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
    firefox: webdriver.Firefox, reader: tuple[str, Queue[PageTranslationResult]], tmp_path: Path,
) -> None:
    console_errors: list[str] = []

    def record_console_error(entry) -> None:
        if entry.level == "error":
            console_errors.append(entry.text)

    firefox.script.add_console_message_handler(record_console_error)
    firefox.script.add_javascript_error_handler(lambda entry: console_errors.append(entry.text))
    assert firefox.install_addon(str(EXTENSION), temporary=True) == "manga-translator-agent@local"
    url, translated = reader
    firefox.get(url)
    wait = WebDriverWait(firefox, 15)

    def translated_overlays(driver: webdriver.Firefox) -> list[WebElement] | bool:
        assert not console_errors, "\n".join(console_errors)
        for badge in driver.find_elements(*ERROR_BADGE):
            assert not badge.is_displayed(), badge.text
        overlays = [overlay for overlay in driver.find_elements(*OVERLAY) if overlay.is_displayed()]
        return overlays if len(overlays) == len(DIALOGUE) else False

    overlays = wait.until(translated_overlays, "Expected both English speech bubbles")
    image = firefox.find_element(By.ID, "manga-page")
    next_image = firefox.find_element(By.ID, "manga-page-2")
    assert firefox.execute_script("""
        const image = arguments[0];
        if (!image.complete || !image.naturalWidth ||
            new URL(image.currentSrc).origin === location.origin) return false;
        const canvas = document.createElement("canvas");
        canvas.getContext("2d").drawImage(image, 0, 0);
        try {
            canvas.toDataURL();
            return false;
        } catch (error) {
            return error.name === "SecurityError";
        }
    """, next_image)

    def next_page_is_below_viewport() -> bool:
        return firefox.execute_script(
            "return arguments[0].getBoundingClientRect().top >= innerHeight", next_image,
        )

    assert next_page_is_below_viewport()
    first = translated.get(timeout=15)
    prefetched = translated.get(timeout=15)
    assert (first.page_index, first.image_width, first.image_height) == (0, *PAGE_SIZE)
    assert (prefetched.page_index, prefetched.image_width, prefetched.image_height) == (
        1, *NEXT_PAGE_SIZE,
    )
    assert prefetched.page_hash != first.page_hash and prefetched.bubbles
    assert next_page_is_below_viewport()

    screenshot_dir = Path(os.environ.get("MANGA_E2E_SCREENSHOT_DIR") or tmp_path)
    screenshot_dir.mkdir(parents=True, exist_ok=True)

    def toggle() -> None:
        ActionChains(firefox).key_down(Keys.ALT).send_keys("t").key_up(Keys.ALT).perform()

    def check_alignment(image: WebElement, current: list[WebElement], suffix: str = "") -> None:
        original_src = image.get_property("currentSrc")
        assert [" ".join(overlay.text.split()) for overlay in current] == [
            english for _, _, english in DIALOGUE
        ]
        rects = [overlay.rect for overlay in current]
        assert firefox.save_screenshot(str(screenshot_dir / f"e2e_translated{suffix}.png"))
        toggle()
        wait.until(lambda _: all(not overlay.is_displayed() for overlay in current))
        assert image.is_displayed() and image.get_property("currentSrc") == original_src
        screenshot = firefox.get_screenshot_as_png()
        (screenshot_dir / f"e2e_original_toggled{suffix}.png").write_bytes(screenshot)

        # Measure the visible Japanese bubbles directly from Firefox's pixels.
        # Isolate the white bubble interiors from the gray artwork and gutters.
        dpr, scroll_x, scroll_y, *edges = firefox.execute_script("""
            const {left, top, right, bottom} = arguments[0].getBoundingClientRect();
            return [devicePixelRatio, scrollX, scrollY, left, top, right, bottom];
        """, image)
        left, top, right, bottom = (
            round(edge * dpr) for edge in edges
        )
        with Image.open(BytesIO(screenshot)) as viewport:
            rendered_page = viewport.crop((left, top, right, bottom)).convert("L")
        rendered_page = rendered_page.point(lambda value: 255 if value >= 240 else 0)
        bubbles = ConnectedComponentDetector().detect(rendered_page)
        assert len(bubbles) == len(rects)
        for actual, bubble in zip(rects, bubbles, strict=True):
            box = bubble.bbox
            expected = {
                "x": (left + box.x) / dpr + scroll_x,
                "y": (top + box.y) / dpr + scroll_y,
                "width": box.width / dpr,
                "height": box.height / dpr,
            }
            assert actual == pytest.approx(expected, abs=2), firefox.execute_script(
                "return getComputedStyle(arguments[0]).objectPosition", image,
            )

        toggle()
        restored = wait.until(translated_overlays, "Expected English overlays after the second Alt+T")
        assert [overlay.rect for overlay in restored] == rects

    check_alignment(image, overlays)
    initial_width = overlays[0].rect["width"]
    firefox.set_window_size(620, 830)
    wait.until(lambda _: overlays[0].rect["width"] < initial_width)
    check_alignment(image, overlays, "_resized")
    firefox.execute_script("arguments[0].scrollIntoView({block: 'start'})", next_image)
    next_overlays = wait.until(translated_overlays, "Expected overlays on the cross-origin page")
    check_alignment(next_image, next_overlays, "_cross_origin")
    assert not console_errors, "\n".join(console_errors)


@pytest.mark.parametrize("reader", [True], indirect=True)
@pytest.mark.filterwarnings("ignore:install_addon is deprecated:DeprecationWarning")
def test_real_firefox_retries_incomplete_page(
    firefox: webdriver.Firefox, reader: tuple[str, Queue[PageTranslationResult]],
) -> None:
    firefox.install_addon(str(EXTENSION), temporary=True)
    url, translated = reader
    firefox.get(url)
    wait = WebDriverWait(firefox, 10)

    def overlays() -> list[str]:
        return [
            " ".join(element.text.split())
            for element in firefox.find_elements(*OVERLAY) if element.is_displayed()
        ]

    first = translated.get(timeout=10)
    assert first.page_index == 0 and first.trace.stop_reason == "max_steps"
    assert first.bubbles[1].source_jp == DIALOGUE[1][1]
    assert first.bubbles[1].translated_en == ""
    wait.until(lambda _: overlays() == [DIALOGUE[0][2]])
    badge = firefox.find_element(*ERROR_BADGE)
    wait.until(lambda _: badge.is_displayed() and "Alt+T" in badge.text)
    assert "incomplete" in badge.text.lower()

    # Prefetch may complete independently while the visible page awaits the reader.
    assert translated.get(timeout=10).page_index == 1
    firefox.set_window_size(850, 830)
    with pytest.raises(Empty):
        translated.get(timeout=1)
    assert overlays() == [DIALOGUE[0][2]]

    def toggle() -> None:
        ActionChains(firefox).key_down(Keys.ALT).send_keys("t").key_up(Keys.ALT).perform()

    toggle()
    wait.until(lambda _: not overlays() and not badge.is_displayed())
    toggle()
    recovered = translated.get(timeout=10)
    assert recovered.page_hash == first.page_hash and recovered.is_reusable()
    wait.until(lambda _: overlays() == [english for _, _, english in DIALOGUE])
    assert not badge.is_displayed()
