"""Find and rectify one whole face-up playing card from image pixels."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from citra4.core import Image, Step

CARD_WIDTH = 160
CARD_HEIGHT = 224
_MIN_AREA_FRACTION = 0.02
_DESTINATION = np.float32(
    [[0, 0], [CARD_WIDTH - 1, 0], [CARD_WIDTH - 1, CARD_HEIGHT - 1], [0, CARD_HEIGHT - 1]]
)


@dataclass(frozen=True)
class CardRectification:
    card: Image | None = None
    box: tuple[int, int, int, int] | None = None
    steps: tuple[Step, ...] = ()


def rectify_card(image: Image, with_steps: bool = False) -> CardRectification:
    """Return a portrait warp and source coordinates when a card outline is found."""
    if image.dtype != np.uint8 or image.ndim not in (2, 3) or min(image.shape[:2]) < 3:
        return CardRectification()
    if image.ndim == 3 and image.shape[2] not in (3, 4):
        return CardRectification()

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    steps = (Step("Card edge mask", edges),) if with_steps else ()
    outline = _find_outline(edges)
    if outline is None:
        return CardRectification(steps=steps)

    corners = _portrait_corners(outline)
    transform = cv2.getPerspectiveTransform(corners, _DESTINATION)
    card = cv2.warpPerspective(image, transform, (CARD_WIDTH, CARD_HEIGHT))
    left, top, width, height = cv2.boundingRect(outline)
    if with_steps:
        overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
        cv2.polylines(overlay, [outline], True, (0, 255, 0, 255), 2)
        steps += (Step("Card outline", overlay), Step("Rectified card", card))
    return CardRectification(card, (left, top, left + width, top + height), steps)


def _find_outline(edges: Image) -> NDArray[np.int32] | None:
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = edges.size * _MIN_AREA_FRACTION
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < min_area:
            break
        perimeter = cv2.arcLength(contour, True)
        outline = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(outline) == 4 and cv2.isContourConvex(outline):
            if cv2.contourArea(outline) >= min_area:
                return outline
    return None


def _portrait_corners(outline: NDArray[np.int32]) -> NDArray[np.float32]:
    corners = outline.reshape(4, 2).astype(np.float32)
    if cv2.contourArea(corners, oriented=True) < 0:
        corners = corners[::-1]
    following = np.roll(corners, -1, axis=0)
    lengths = np.linalg.norm(following - corners, axis=1)
    # Either opposing pair can be the short sides under mild perspective distortion.
    short_side = int(lengths[0] + lengths[2] > lengths[1] + lengths[3])
    opposite = short_side + 2
    midpoints = (corners + following) / 2
    start = min((short_side, opposite), key=lambda index: tuple(midpoints[index, ::-1]))
    return np.roll(corners, -start, axis=0)
