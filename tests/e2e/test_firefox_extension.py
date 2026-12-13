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
from shutil import copytree
from threading import Thread
from urllib.request import ProxyHandler, Request, build_opener

import pytest
from PIL import Image, ImageChops, ImageDraw, ImageFont
from selenium import webdriver
from selenium.webdriver import ActionChains, Keys
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.remote.webelement import WebElement
from selenium.webdriver.support import expected_conditions as EC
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
NEXT_PAGE_SIZE = (720, 960)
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
def partial_attempts() -> int:
    return 0


@pytest.fixture
def require_image_cookie() -> bool:
    return False


@pytest.fixture
def reader(tmp_path: Path, partial_attempts: int, require_image_cookie: bool) -> Iterator[tuple[str, Queue[PageTranslationResult]]]:
    translations = [
        {"bubble_id": f"b{index}", "text": english}
        for index, (_, _, english) in enumerate(DIALOGUE, 1)
    ]
    scripted = []
    if partial_attempts:
        scripted.append(LLMResponse(json.dumps({"translations": translations[:1]})))
        scripted.append(LLMResponse(json.dumps({"translations": translations})))  # Prefetch.
        scripted.extend(LLMResponse("{}") for _ in range(partial_attempts - 1))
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
    with Image.open(next_page) as artwork:
        exif = Image.Exif()
        exif[274] = 6
        artwork.transpose(Image.Transpose.ROTATE_90).save(
            next_page.with_suffix(".jpg"), quality=95, exif=exif,
        )
    next_page = next_page.with_suffix(".jpg")
    cookie = "reader_session=authorized"

    class ReaderHandler(SimpleHTTPRequestHandler):
        def end_headers(self) -> None:
            if require_image_cookie and self.path == "/reader.html":
                self.send_header("Set-Cookie", f"{cookie}; Path=/; HttpOnly")
            super().end_headers()

    class ImageHandler(SimpleHTTPRequestHandler):
        def do_GET(self) -> None:
            if require_image_cookie and self.headers.get("Cookie") != cookie:
                self.send_error(403)
                return
            super().do_GET()

    handler = partial(ReaderHandler, directory=web_root)
    image_handler = partial(ImageHandler, directory=image_root)

    translated: Queue[PageTranslationResult] = Queue()

    class RecordingAgent(MangaTranslationAgent):
        def translate_page(
            self, image_bytes: bytes, series_id: str, page_index: int = 0,
            force_refresh: bool = False,
        ) -> PageTranslationResult:
            result = super().translate_page(image_bytes, series_id, page_index, force_refresh)
            translated.put(result)
            return result

    with Storage(tmp_path / "state.sqlite3") as storage:
        agent = RecordingAgent(
            provider, storage, ConnectedComponentDetector(), ocr, JMdictLookup(),
            config=AgentConfig(max_steps=1) if partial_attempts else None,
        )
        with (
            serve(create_server(agent, port=0)) as backend_origin,
            serve(ThreadingHTTPServer(("127.0.0.1", 0), image_handler)) as image_origin,
        ):
            (web_root / "reader.html").write_text(
                FIXTURE.read_text(encoding="utf-8")
                .replace("__BACKEND_ORIGIN__", backend_origin)
                .replace("__IMAGE_ORIGIN__", image_origin)
                .replace("manga-page-2.png", next_page.name),
                encoding="utf-8",
            )
            with serve(ThreadingHTTPServer(("127.0.0.1", 0), handler)) as origin:
                request = Request(f"{image_origin}/{next_page.name}", headers={"Origin": origin, "Cookie": cookie})
                with build_opener(ProxyHandler({})).open(request, timeout=5) as response:
                    assert "Access-Control-Allow-Origin" not in response.headers
                yield f"{origin}/reader.html", translated


@pytest.fixture
def firefox(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[webdriver.Firefox]:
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
    options.set_preference("browser.dom.window.dump.enabled", True)
    service = Service(log_output=str(tmp_path / "firefox.log"))
    with webdriver.Firefox(options=options, service=service) as driver:
        driver.set_window_size(1000, 830)
        yield driver


@pytest.fixture
def extension_console(firefox: webdriver.Firefox, tmp_path: Path) -> Iterator[None]:
    console_errors: list[str] = []

    def record_console_error(entry) -> None:
        if entry.level == "error":
            console_errors.append(entry.text)

    firefox.script.add_console_message_handler(record_console_error)
    firefox.script.add_javascript_error_handler(lambda entry: console_errors.append(entry.text))

    # Firefox 161 / Selenium 4.54 BiDi delivered none of the background console.error,
    # uncaught exception, or unhandled rejection probes from the hidden event page.
    # Observe the event page before background.js runs and forward errors to geckodriver.
    addon = tmp_path / "observed-extension"
    copytree(EXTENSION, addon)
    manifest_path = addon / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["background"]["scripts"].insert(0, "observe-background.js")
    manifest["content_scripts"][0]["js"].insert(0, "force-raw-capture.js")
    manifest_path.write_text(json.dumps(manifest))
    # Firefox can allow the extension's canvas export even when the page's canvas
    # is tainted. Exercise the raw capture path explicitly for the rotated JPEG.
    (addon / "force-raw-capture.js").write_text("""
        (() => {
          const drawImage = CanvasRenderingContext2D.prototype.drawImage;
          CanvasRenderingContext2D.prototype.drawImage = function (image, ...args) {
            if (image.id === "manga-page-2") throw new DOMException("Tainted canvas", "SecurityError");
            return drawImage.call(this, image, ...args);
          };
        })();
    """)
    (addon / "observe-background.js").write_text(r"""
        (() => {
          const report = (...args) => dump("MTA_BACKGROUND_ERROR " + args.map(String).join(" ") + "\n");
          window.addEventListener("error", (event) => report(event.message));
          window.addEventListener("unhandledrejection", (event) => report(event.reason));
          const original = console.error.bind(console);
          console.error = (...args) => { report(...args); original(...args); };
          dump("MTA_BACKGROUND_READY\n");
        })();
    """)
    # Task 9 specifies the temporary add-on API, which newer Selenium deprecates.
    assert firefox.install_addon(str(addon), temporary=True) == "i-want-to-read-manga-at-all-cost@local"
    yield
    log = (tmp_path / "firefox.log").read_text(errors="replace")
    assert "MTA_BACKGROUND_READY" in log, log
    console_errors.extend(line for line in log.splitlines() if "MTA_BACKGROUND_ERROR" in line)
    assert not console_errors, "\n".join(console_errors)


@pytest.mark.parametrize("require_image_cookie", [True])
@pytest.mark.filterwarnings("ignore:install_addon is deprecated:DeprecationWarning")
def test_real_firefox_loads_extension_translates_aligns_and_toggles(
    firefox: webdriver.Firefox, extension_console: None,
    reader: tuple[str, Queue[PageTranslationResult]], tmp_path: Path,
) -> None:
    url, translated = reader
    firefox.get(url)
    wait = WebDriverWait(firefox, 15)

    def translated_overlays(driver: webdriver.Firefox) -> list[WebElement] | bool:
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

    firefox.execute_script("""
        Object.assign(arguments[0].style, {
            width: "740px", height: "990px", border: "4px solid #333",
            padding: "6px 8px", objectFit: "none", objectPosition: "12px 18px",
            transform: "scale(0.5)", transformOrigin: "top left",
        });
        window.scrollTo(0, 0);
    """, image)
    wait.until(lambda _: firefox.execute_script("""
        const layer = arguments[0].parentElement;
        return !layer.hidden && layer.getBoundingClientRect().width === 370;
    """, overlays[0]))
    assert overlays[0].rect["width"] == pytest.approx(first.bubbles[0].bbox.width / 2)
    check_alignment(image, overlays, "_scaled_none")


@pytest.mark.parametrize("partial_attempts", [1, 2])
@pytest.mark.filterwarnings("ignore:install_addon is deprecated:DeprecationWarning")
def test_real_firefox_retries_incomplete_page(
    firefox: webdriver.Firefox, extension_console: None,
    reader: tuple[str, Queue[PageTranslationResult]], partial_attempts: int,
) -> None:
    url, translated = reader
    firefox.get(url)
    wait = WebDriverWait(firefox, 10)

    def overlays() -> list[str]:
        return firefox.execute_script(r"""
            return Array.from(document.querySelectorAll(".mta-bubble-overlay"))
                .filter(element => element.getClientRects().length)
                .map(element => element.textContent.trim().replace(/\s+/g, " "));
        """)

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

    image = firefox.find_element(By.ID, "manga-page")

    def original_bubble_pixels() -> Image.Image:
        # Sample the second bubble using the fixture's contained artwork and offsets.
        left, top, width, height, dpr = firefox.execute_script("""
            const {left, top, width, height} = arguments[0].getBoundingClientRect();
            return [left, top, width, height, devicePixelRatio];
        """, image)
        scale = min(width / PAGE_SIZE[0], height / PAGE_SIZE[1])
        artwork_x = left + width - PAGE_SIZE[0] * scale - 10
        artwork_y = top + height - PAGE_SIZE[1] * scale - 20
        box = DIALOGUE[1][0]
        with Image.open(BytesIO(firefox.get_screenshot_as_png())) as viewport:
            return viewport.convert("RGB").crop(tuple(round(edge * dpr) for edge in (
                artwork_x + box.x * scale, artwork_y + box.y * scale,
                artwork_x + box.right * scale, artwork_y + box.bottom * scale,
            )))

    first_overlay = firefox.find_element(*OVERLAY)
    partial_pixels = original_bubble_pixels()
    toggle()
    wait.until(lambda _: not overlays() and not badge.is_displayed())
    original_pixels = original_bubble_pixels()
    darkest, lightest = original_pixels.convert("L").getextrema()
    assert darkest < 128 and lightest == 255
    assert ImageChops.difference(partial_pixels, original_pixels).getbbox() is None
    toggle()
    recovered = translated.get(timeout=10)
    if partial_attempts == 2:
        assert not recovered.is_reusable() and not recovered.cache_hit
        wait.until(EC.staleness_of(first_overlay))
        wait.until(lambda _: "Toggle Alt+T" in badge.text)
        assert overlays() == [DIALOGUE[0][2]]
        with pytest.raises(Empty):
            translated.get(timeout=1)
        toggle()
        toggle()
        recovered = translated.get(timeout=10)
    assert recovered.page_hash == first.page_hash and recovered.is_reusable()
    assert not recovered.cache_hit
    wait.until(lambda _: overlays() == [english for _, _, english in DIALOGUE])
    assert not badge.is_displayed()


@pytest.mark.filterwarnings("ignore:install_addon is deprecated:DeprecationWarning")
def test_real_firefox_prefetch_skips_completed_page(
    firefox: webdriver.Firefox, extension_console: None,
    reader: tuple[str, Queue[PageTranslationResult]],
) -> None:
    url, translated = reader
    firefox.get(url)
    assert translated.get(timeout=15).page_index == 0
    assert translated.get(timeout=15).page_index == 1

    # Replace the visible anchor while keeping its completed descriptor in the chapter.
    firefox.execute_async_script("""
        const done = arguments[0];
        const completed = document.querySelector("#manga-page");
        const anchor = completed.cloneNode();
        anchor.id = "new-anchor";
        const upcoming = [];
        for (let index = 2; index < 5; index++) {
            const page = anchor.cloneNode();
            page.id = "new-page-" + index;
            page.src += "?page=" + index;
            upcoming.push(page);
        }
        Promise.all([anchor, ...upcoming].map(page => page.decode())).then(() => {
            completed.before(anchor);
            completed.style.visibility = "hidden";
            document.querySelector("#manga-page-2").remove();
            completed.parentElement.append(...upcoming);
            done(true);
        }, error => done(String(error)));
    """) is True
    assert translated.get(timeout=8).page_index == 0
    assert translated.get(timeout=8).page_index == 2
    assert translated.get(timeout=8).page_index == 3
    with pytest.raises(Empty):
        translated.get(timeout=1)


@pytest.mark.filterwarnings("ignore:install_addon is deprecated:DeprecationWarning")
def test_real_firefox_clips_overlays_to_scroll_pane(
    firefox: webdriver.Firefox, extension_console: None,
    reader: tuple[str, Queue[PageTranslationResult]],
) -> None:
    url, _ = reader
    firefox.get(url)
    wait = WebDriverWait(firefox, 5)
    overlay = wait.until(EC.visibility_of_element_located(OVERLAY))
    firefox.execute_script("""
        const pane = document.querySelector("main");
        Object.assign(pane.style, {
            height: "190px", paddingBottom: "0", overflow: "auto", border: "8px solid #333",
        });
        arguments[0].style.backgroundColor = "rgb(255, 0, 255)";
    """, overlay)

    def clipped_at_top(_: webdriver.Firefox) -> bool:
        x, top, bottom, edge, dpr = firefox.execute_script("""
            const bubble = arguments[0].getBoundingClientRect();
            const pane = document.querySelector("main");
            return [bubble.left + 5, bubble.top, bubble.bottom,
                pane.getBoundingClientRect().top + pane.clientTop, devicePixelRatio];
        """, overlay)
        if not top + 5 < edge < bottom - 5:
            return False
        with Image.open(BytesIO(firefox.get_screenshot_as_png())) as screenshot:
            pixels = screenshot.convert("RGB")
            pink = (255, 0, 255)
            return (pixels.getpixel((round(x * dpr), round((edge + 4) * dpr))) == pink
                    and pixels.getpixel((round(x * dpr), round((edge - 4) * dpr))) != pink)

    firefox.execute_script('document.querySelector("main").scrollTop = 75')
    wait.until(clipped_at_top, "Expected the first bubble to be painted only inside the pane")
    firefox.execute_script("""
        const pane = document.querySelector("main");
        pane.style.height = "60px";
        pane.scrollTop = 670;
    """)
    wait.until(lambda _: not overlay.is_displayed())
    firefox.execute_script("""
        const pane = document.querySelector("main");
        pane.style.height = "190px";
        pane.scrollTop = 75;
    """)
    wait.until(clipped_at_top)
    firefox.set_window_size(600, 830)
    wait.until(clipped_at_top)
