"""Local OCR-based Editorial headline positioning."""

CANVAS_WIDTH = 1080
CANVAS_HEIGHT = 1920

HEADLINE_POSITIONS = (220, 520, 820)

# Shared social media safe-area margins.
SAFE_TOP = 220
SAFE_BOTTOM = 420
SAFE_LEFT = 80
SAFE_RIGHT = 180

HEADLINE_LEFT = SAFE_LEFT
HEADLINE_RIGHT = SAFE_RIGHT
HEADLINE_HEIGHT = 280
TEXT_MARGIN = 24


def overlap_area(a, b):
    width = max(
        0, min(a[2], b[2]) - max(a[0], b[0])
    )
    height = max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return width * height


def text_rectangle(region):
    x = float(region["x"])
    y = float(region["y"])
    w = float(region["width"])
    h = float(region["height"])

    return (
        max(0, x * CANVAS_WIDTH - TEXT_MARGIN),
        max(0, y * CANVAS_HEIGHT - TEXT_MARGIN),
        min(CANVAS_WIDTH,
            (x + w) * CANVAS_WIDTH + TEXT_MARGIN),
        min(CANVAS_HEIGHT,
            (y + h) * CANVAS_HEIGHT + TEXT_MARGIN),
    )


def choose_headline_position(frames):
    """Choose one stable headline position per clip."""
    scores = {}

    for top in HEADLINE_POSITIONS:
        if top < SAFE_TOP:
            continue

        if top + HEADLINE_HEIGHT > CANVAS_HEIGHT - SAFE_BOTTOM:
            continue

        headline = (
            HEADLINE_LEFT,
            top,
            CANVAS_WIDTH - HEADLINE_RIGHT,
            top + HEADLINE_HEIGHT,
        )

        score = 0.0

        for regions in frames:
            for region in regions:
                confidence = float(
                    region.get("confidence", 0)
                )

                if confidence < 0.3:
                    continue

                score += overlap_area(
                    headline,
                    text_rectangle(region),
                ) * confidence

        scores[top] = score

    selected = min(
        scores,
        key=lambda top: scores[top],
    )

    return selected, scores
