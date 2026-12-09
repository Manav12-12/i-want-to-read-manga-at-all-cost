"""Find bright enclosed regions and order them for Japanese reading."""

from collections import deque
from typing import Protocol, runtime_checkable

from PIL import Image

from .models import BoundingBox, DetectedBubble


def _reading_bands(boxes: list[BoundingBox]) -> list[list[BoundingBox]]:
    bands: list[list[BoundingBox]] = []
    bottom = -1
    for box in sorted(boxes, key=lambda box: (box.y, -box.right)):
        if box.y >= bottom:
            bands.append([])
        bands[-1].append(box)
        bottom = max(bottom, box.bottom)
    return bands


def _column_order(boxes: list[BoundingBox]) -> list[BoundingBox]:
    columns: list[list[BoundingBox]] = []
    spans: list[tuple[int, int]] = []
    # Establish columns with narrower bubbles before assigning spanning dialogue.
    for box in sorted(boxes, key=lambda box: (box.width, -box.right, box.y)):
        matches = []
        for index, (left, right) in enumerate(spans):
            overlap = min(box.right, right) - max(box.x, left)
            if overlap > 0:
                matches.append((overlap, right, index))
        if not matches:
            spans.append((box.x, box.right))
            columns.append([box])
            continue
        _, _, index = max(matches)
        columns[index].append(box)
        # A bridge belongs to one column and must not expand its span.
        if len(matches) == 1:
            left, right = spans[index]
            spans[index] = (min(left, box.x), max(right, box.right))
    return [
        box
        for index in sorted(range(len(columns)), key=lambda index: spans[index][1], reverse=True)
        for box in sorted(columns[index], key=lambda box: (box.y, -box.right))
    ]


def sort_bubbles_rtl(
    boxes: list[BoundingBox], page_width: int, page_height: int
) -> list[DetectedBubble]:
    """Keep columns together within the tiers separated by wide narration."""
    ordered: list[BoundingBox] = []
    tier: list[BoundingBox] = []
    for box in sorted(boxes, key=lambda box: (box.center()[1], -box.right)):
        if box.width >= page_width * 0.6:
            ordered.extend(_column_order(tier))
            ordered.append(box)
            tier = []
        else:
            tier.append(box)
    ordered.extend(_column_order(tier))
    return [
        DetectedBubble(f"b{index + 1}", box, index, box.width < page_width * 0.6)
        for index, box in enumerate(ordered)
    ]


@runtime_checkable
class BubbleDetector(Protocol):
    def detect(self, page: Image.Image) -> list[DetectedBubble]: ...


class StaticDetector:
    def __init__(self, regions: list[BoundingBox] | list[DetectedBubble]):
        self.regions = list(regions)

    def detect(self, page: Image.Image) -> list[DetectedBubble]:
        if all(isinstance(region, DetectedBubble) for region in self.regions):
            return [region for region in self.regions if isinstance(region, DetectedBubble)]
        return sort_bubbles_rtl(
            [region for region in self.regions if isinstance(region, BoundingBox)],
            *page.size,
        )


class ConnectedComponentDetector:
    """Detect enclosed bright components on a bounded-size grayscale image."""

    def detect(self, page: Image.Image) -> list[DetectedBubble]:
        image = page.convert("L")
        image.thumbnail((768, 1024))
        width, height = image.size
        pixels = bytearray(image.tobytes())
        regions = []
        for start, value in enumerate(pixels):
            if value < 215:
                continue
            queue = deque([start])
            pixels[start] = 0
            left = right = start % width
            top = bottom = start // width
            count = 0
            while queue:
                pixel = queue.popleft()
                x, y = pixel % width, pixel // width
                left, right = min(left, x), max(right, x)
                top, bottom = min(top, y), max(bottom, y)
                count += 1
                for neighbor, valid in (
                    (pixel - 1, x > 0),
                    (pixel + 1, x + 1 < width),
                    (pixel - width, y > 0),
                    (pixel + width, y + 1 < height),
                ):
                    if valid and pixels[neighbor] >= 215:
                        pixels[neighbor] = 0
                        queue.append(neighbor)
            area = (right - left + 1) * (bottom - top + 1)
            if left == 0 or top == 0 or right == width - 1 or bottom == height - 1:
                continue
            if count < max(40, width * height * 0.0015) or area > width * height * 0.45:
                continue
            if count < area * 0.35:
                continue
            x0 = round(left * page.width / width)
            y0 = round(top * page.height / height)
            x1 = round((right + 1) * page.width / width)
            y1 = round((bottom + 1) * page.height / height)
            regions.append(BoundingBox(x0, y0, x1 - x0, y1 - y0))

        ordered = []
        for band in _reading_bands(regions):
            ordered.extend(bubble.bbox for bubble in sort_bubbles_rtl(band, *page.size))
        return [
            DetectedBubble(f"b{index + 1}", box, index, box.width < page.width * 0.6)
            for index, box in enumerate(ordered)
        ]
