from __future__ import annotations

import json
from importlib.resources import files

from PIL import Image, ImageDraw
import pytest

from manga_agent.detector import (
    BubbleDetector,
    ConnectedComponentDetector,
    StaticDetector,
    sort_bubbles_rtl,
)
from manga_agent.models import BoundingBox, DetectedBubble, OcrCandidate
from manga_agent.ocr import (
    MangaOcrEngine,
    MockOcrEngine,
    OcrEngine,
    classify_ocr_candidate,
)


def test_classifies_all_bundled_sfx_forms_at_high_confidence():
    entries = json.loads(files("manga_agent").joinpath("data", "jmdict_core.json").read_text(
        encoding="utf-8",
    ))
    for entry in entries:
        if "SFX" in entry.get("notes", ""):
            for term in (entry["kanji"], entry["reading"], *entry.get("aliases", [])):
                if term:
                    candidate = classify_ocr_candidate("b1", f"{term}！", 0.98)
                    assert candidate.is_sfx and candidate.needs_vision_fallback, term

    dialogue = classify_ocr_candidate("b1", "コーヒー！", 0.98)
    assert not dialogue.is_sfx and not dialogue.needs_vision_fallback


def _make_manga_page_with_bubbles() -> tuple[Image.Image, list[BoundingBox]]:
    """Create a realistic synthetic manga page PNG with dark panels and bright bubbles."""
    width, height = 800, 1200
    # White outer page margin with dark panel interiors
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Top panel (dark gray tone) and bottom panel (mid gray tone)
    draw.rectangle((30, 30, 770, 560), fill=(70, 70, 70), outline=(0, 0, 0), width=4)
    draw.rectangle((30, 590, 770, 1170), fill=(110, 110, 110), outline=(0, 0, 0), width=4)

    # Expected speech bubbles in RTL reading order:
    # 1. Top wide narration box
    wide_top = BoundingBox(70, 55, 660, 95)
    draw.rectangle(
        (wide_top.x, wide_top.y, wide_top.right, wide_top.bottom),
        fill=(255, 255, 255),
        outline=(0, 0, 0),
        width=3,
    )
    # Draw dark stroke patterns simulating text inside the bubble
    for tx in range(130, 680, 45):
        draw.rectangle((tx, 75, tx + 16, 130), fill=(15, 15, 15))

    # 2. Right-column speech bubble in top panel
    right_bubble = BoundingBox(520, 210, 190, 280)
    draw.ellipse(
        (right_bubble.x, right_bubble.y, right_bubble.right, right_bubble.bottom),
        fill=(255, 255, 255),
        outline=(0, 0, 0),
        width=3,
    )
    for ty in range(255, 435, 30):
        draw.rectangle((595, ty, 635, ty + 14), fill=(10, 10, 10))

    # 3. Left-column speech bubble in top panel
    left_bubble = BoundingBox(90, 230, 190, 260)
    draw.ellipse(
        (left_bubble.x, left_bubble.y, left_bubble.right, left_bubble.bottom),
        fill=(255, 255, 255),
        outline=(0, 0, 0),
        width=3,
    )
    for ty in range(275, 430, 30):
        draw.rectangle((165, ty, 205, ty + 14), fill=(10, 10, 10))

    # 4. Bottom-panel right bubble
    bottom_right = BoundingBox(500, 660, 210, 320)
    draw.ellipse(
        (bottom_right.x, bottom_right.y, bottom_right.right, bottom_right.bottom),
        fill=(255, 255, 255),
        outline=(0, 0, 0),
        width=3,
    )
    for ty in range(720, 910, 34):
        draw.rectangle((585, ty, 625, ty + 16), fill=(10, 10, 10))

    return img, [wide_top, right_bubble, left_bubble, bottom_right]


def test_rtl_sort_preserves_right_to_left_order_with_wide_spanning_narration():
    # Top wide narration banner, then right column (top -> bottom), then left column (top -> bottom)
    wide_top = BoundingBox(50, 20, 700, 90)
    right_upper = BoundingBox(520, 160, 200, 180)
    right_lower = BoundingBox(500, 420, 200, 180)
    left_upper = BoundingBox(80, 180, 200, 180)
    left_lower = BoundingBox(90, 440, 200, 180)

    ordered = sort_bubbles_rtl(
        [left_lower, right_lower, left_upper, wide_top, right_upper],
        800,
        1200,
    )
    centers = [b.bbox.center() for b in ordered]
    assert centers == [
        wide_top.center(),
        right_upper.center(),
        right_lower.center(),
        left_upper.center(),
        left_lower.center(),
    ]
    assert [b.order_index for b in ordered] == [0, 1, 2, 3, 4]
    assert [b.bubble_id for b in ordered] == ["b1", "b2", "b3", "b4", "b5"]
    assert ordered[0].is_vertical is False
    assert all(b.is_vertical is True for b in ordered[1:])


def test_rtl_sort_with_middle_and_bottom_wide_spanning_narration():
    # Upper tier: right then left; middle spanning banner; lower tier: right then left; bottom banner
    upper_right = BoundingBox(520, 40, 180, 200)
    upper_left = BoundingBox(90, 60, 180, 200)
    wide_mid = BoundingBox(40, 320, 720, 80)
    lower_right = BoundingBox(540, 460, 180, 220)
    lower_left = BoundingBox(100, 470, 180, 220)
    wide_bottom = BoundingBox(60, 920, 680, 90)

    shuffled = [
        wide_bottom,
        lower_left,
        upper_left,
        wide_mid,
        lower_right,
        upper_right,
    ]
    ordered = sort_bubbles_rtl(shuffled, 800, 1200)
    assert [b.bbox for b in ordered] == [
        upper_right,
        upper_left,
        wide_mid,
        lower_right,
        lower_left,
        wide_bottom,
    ]


def test_rtl_sort_handles_empty_and_three_columns():
    assert sort_bubbles_rtl([], 800, 1200) == []

    col_right = BoundingBox(580, 100, 160, 200)
    col_mid_top = BoundingBox(320, 90, 160, 180)
    col_mid_bot = BoundingBox(330, 340, 160, 180)
    col_left = BoundingBox(60, 110, 160, 200)

    ordered = sort_bubbles_rtl([col_left, col_mid_bot, col_right, col_mid_top], 800, 1200)
    assert [b.bbox for b in ordered] == [col_right, col_mid_top, col_mid_bot, col_left]


def test_connected_component_detector_locates_bright_speech_bubbles():
    img, expected_boxes = _make_manga_page_with_bubbles()
    detector = ConnectedComponentDetector()
    assert isinstance(detector, BubbleDetector)

    detected = detector.detect(img)
    assert len(detected) == len(expected_boxes)

    # Check each detected bubble aligns closely with its expected box in RTL order
    for det, exp in zip(detected, expected_boxes):
        assert abs(det.bbox.x - exp.x) <= 8
        assert abs(det.bbox.y - exp.y) <= 8
        assert abs(det.bbox.width - exp.width) <= 12
        assert abs(det.bbox.height - exp.height) <= 12
        assert det.bg_hex == "#FFFFFF"


def test_connected_component_detector_handles_white_panel_with_outlined_bubble():
    # White page, white panel with black border, and a black-outlined speech bubble inside
    img = Image.new("RGB", (600, 800), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 40, 560, 760), fill=(255, 255, 255), outline=(0, 0, 0), width=4)
    bubble = BoundingBox(340, 120, 160, 240)
    draw.ellipse(
        (bubble.x, bubble.y, bubble.right, bubble.bottom),
        fill=(255, 255, 255),
        outline=(0, 0, 0),
        width=4,
    )
    draw.rectangle((400, 180, 430, 290), fill=(20, 20, 20))

    detector = ConnectedComponentDetector()
    detected = detector.detect(img)
    assert len(detected) == 1
    assert abs(detected[0].bbox.x - bubble.x) <= 8
    assert abs(detected[0].bbox.y - bubble.y) <= 8
    assert abs(detected[0].bbox.width - bubble.width) <= 12
    assert abs(detected[0].bbox.height - bubble.height) <= 12


def test_static_detector_supports_bounding_boxes_and_detected_bubbles():
    img = Image.new("RGB", (800, 1200), (255, 255, 255))
    left = BoundingBox(100, 100, 150, 200)
    right = BoundingBox(550, 100, 150, 200)

    box_detector = StaticDetector([left, right])
    assert isinstance(box_detector, BubbleDetector)
    ordered = box_detector.detect(img)
    assert [b.bbox for b in ordered] == [right, left]
    assert [b.bubble_id for b in ordered] == ["b1", "b2"]

    custom = [DetectedBubble("custom-1", left, order_index=0, bg_hex="#FAFAFA")]
    preset_detector = StaticDetector(custom)
    assert preset_detector.detect(img) == custom


def test_classify_ocr_flags_low_confidence_garbage_and_sfx():
    low = classify_ocr_candidate("b1", "何??#", 0.45)
    assert low.needs_vision_fallback is True
    sfx = classify_ocr_candidate("b2", "ゴゴゴゴ", 0.91)
    assert sfx.is_sfx is True and sfx.needs_vision_fallback is True
    clean = classify_ocr_candidate("b3", "早く行こう！", 0.94)
    assert clean.needs_vision_fallback is False and clean.is_sfx is False


def test_classify_ocr_edge_cases():
    # Empty / whitespace text always escalates
    empty = classify_ocr_candidate("b_empty", "   ", 0.99)
    assert empty.needs_vision_fallback is True and empty.is_sfx is False

    # High-confidence garbled text still escalates
    garbled = classify_ocr_candidate("b_garb", "何??#", 0.96)
    assert garbled.needs_vision_fallback is True

    # Pure ASCII noise escalates
    noise = classify_ocr_candidate("b_noise", "###@!%", 0.98)
    assert noise.needs_vision_fallback is True

    # Low-confidence clean Japanese escalates
    low_clean = classify_ocr_candidate("b_low", "大丈夫ですか？", 0.65, confidence_threshold=0.72)
    assert low_clean.needs_vision_fallback is True and low_clean.is_sfx is False

    # Reduplicated and trailing-sokuon katakana SFX
    doki = classify_ocr_candidate("b_doki", "ドキドキ", 0.95)
    assert doki.is_sfx is True and doki.needs_vision_fallback is True

    don = classify_ocr_candidate("b_don", "ドンッ！", 0.93)
    assert don.is_sfx is True and don.needs_vision_fallback is True

    # Normal katakana character name or loanword dialogue is not misclassified as SFX
    name = classify_ocr_candidate("b_name", "ルフィ！", 0.95)
    assert name.is_sfx is False and name.needs_vision_fallback is False

    sentence = classify_ocr_candidate("b_sent", "先輩、待って！", 0.90)
    assert sentence.is_sfx is False and sentence.needs_vision_fallback is False


def test_mock_ocr_engine_and_lazy_manga_ocr_engine():
    img = Image.new("RGB", (400, 600), (255, 255, 255))
    b1 = DetectedBubble("b1", BoundingBox(200, 40, 120, 180), order_index=0)
    b2 = DetectedBubble("b2", BoundingBox(40, 40, 120, 180), order_index=1)

    mock = MockOcrEngine({"b1": ("早く行こう！", 0.95), "b2": ("ゴゴゴゴ", 0.90)})
    assert isinstance(mock, OcrEngine)
    c1 = mock.recognize(img, b1)
    c2 = mock.recognize(img, b2)
    assert c1.needs_vision_fallback is False and c1.raw_text == "早く行こう！"
    assert c2.is_sfx is True and c2.needs_vision_fallback is True
    assert mock.calls == ["b1", "b2"]

    # MangaOcrEngine with injected loader runs offline and crops the bubble
    seen_sizes: list[tuple[int, int]] = []

    def fake_model(crop: Image.Image) -> str:
        seen_sizes.append(crop.size)
        return "行くぞ！"

    engine = MangaOcrEngine(loader=lambda: fake_model, padding_px=0)
    assert isinstance(engine, OcrEngine)
    assert engine.is_available() is True
    out = engine.recognize(img, b1)
    assert out == OcrCandidate("b1", "行くぞ！", 0.0, is_sfx=False, needs_vision_fallback=True)
    assert seen_sizes == [(120, 180)]

    # When loader raises ImportError and fallback_on_missing=True, gracefully escalate to vision
    def missing_loader():
        raise ImportError("No module named 'manga_ocr'")

    fallback_engine = MangaOcrEngine(loader=missing_loader, fallback_on_missing=True)
    fb = fallback_engine.recognize(img, b1)
    assert fb.raw_text == "" and fb.confidence == 0.0 and fb.needs_vision_fallback is True

    strict_engine = MangaOcrEngine(loader=missing_loader, fallback_on_missing=False)
    with pytest.raises(ImportError):
        strict_engine.recognize(img, b1)


@pytest.mark.parametrize(("confidence", "escalate"), [(0.91, False), (0.41, True)])
def test_manga_ocr_adapter_preserves_reported_confidence(confidence, escalate):
    image = Image.new("RGB", (100, 100))
    bubble = DetectedBubble("b1", BoundingBox(10, 10, 50, 50), 0)
    engine = MangaOcrEngine(loader=lambda: lambda crop: ("大丈夫ですか？", confidence))
    candidate = engine.recognize(image, bubble)
    assert candidate.confidence == confidence
    assert candidate.needs_vision_fallback is escalate


@pytest.mark.parametrize("text", ["何??#", "何＃＄％＆", "何★※§"])
def test_high_confidence_ocr_escalates_unicode_and_ascii_junk(text):
    candidate = classify_ocr_candidate("b1", text, 0.95)
    assert candidate.needs_vision_fallback and not candidate.is_sfx
    assert candidate.raw_text == text


@pytest.mark.parametrize("text", ["「何！？」", "『うーん…』", "え〜、あ・の。", "何?!"])
def test_dialogue_punctuation_does_not_trigger_vision(text):
    candidate = classify_ocr_candidate("b1", text, 0.95)
    assert not candidate.needs_vision_fallback and not candidate.is_sfx
