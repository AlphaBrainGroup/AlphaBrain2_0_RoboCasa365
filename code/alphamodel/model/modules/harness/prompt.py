"""Render Harness conditions as user-turn items and annotated trace images for methods 1 and 2.

The Harness segment follows the task text, so in Qwen's causal attention nothing before it can see it:

    [views] <instruction> [STATE] ... [ACTION]
    Subtask: pick up the red cup
    Target point (base, m): (0.42, -0.10, 0.15)
    Goal image:<image>
    Trace image:<copy of the main view with the 2D trace (blue at t0 -> red at t_g) and 2D point marks>
    [H_1 ... H_Kh]                                      (method 1 only)

Absent conditions produce nothing. Token positions and attention masks belong to `harness/attention.py`.
The input processor handles dropout.
"""

import json

from PIL import Image, ImageDraw

from alphamodel.model.interfaces import HarnessConditions, TargetPoint


def render_conditions(conditions: HarnessConditions, views: list[Image.Image], render_cfg) -> list[dict]:
    """The Harness segment as user-turn items, to append after the task text.

    Args:
        conditions: the sample's conditions after dropout.
        views: the slow-observation views; the trace image is drawn on a copy of `views[render_cfg.main_view]`.
        render_cfg: `framework.harness` (uses `main_view`, `image_size`, and `point_2d_format`).
    """
    # Step 1: text lines (subtask, points written as text)
    lines = []
    if conditions.subtask is not None:
        lines.append(f"Subtask: {conditions.subtask}")
    lines += [_point_text(point, render_cfg.point_2d_format) for point in conditions.points if point.render == "text"]
    items = [{"type": "text", "text": "".join(f"\n{line}" for line in lines)}] if lines else []

    # Step 2: goal image
    if conditions.goal_image is not None:
        items += [
            {"type": "text", "text": "\nGoal image:"},
            {"type": "image", "image": _shrink(conditions.goal_image, render_cfg.image_size)},
        ]

    # Step 3: trace image (2D trace and 2D points rendered as marks)
    marks = [point for point in conditions.points if point.render == "mark"]
    if conditions.trace_2d is not None or marks:
        trace_image = draw_trace_image(views[render_cfg.main_view], conditions.trace_2d, marks)
        items += [
            {"type": "text", "text": "\nTrace image:"},
            {"type": "image", "image": _shrink(trace_image, render_cfg.image_size)},
        ]
    return items


def draw_trace_image(view: Image.Image, trace_2d, marks: list[TargetPoint]) -> Image.Image:
    """Copy of the main view with the 2D trace (colour fading from blue at t0 to red at t_g) and circled 2D points.

    Args:
        view: main (fixed third-person) camera frame; left unchanged.
        trace_2d: [N, 2] path in Qwen 0-1000 image coordinates, ordered in time, or None.
        marks: 2D points to circle, in the same coordinates.
    """
    image = view.convert("RGB")  # convert returns a copy
    draw = ImageDraw.Draw(image)
    width, height = image.size
    stroke = max(2, round(min(width, height) / 100))
    if trace_2d is not None:
        pixels = [(u / 1000 * width, v / 1000 * height) for u, v in trace_2d]
        for i in range(len(pixels) - 1):
            fraction = i / max(len(pixels) - 2, 1)
            colour = (round(255 * fraction), 0, round(255 * (1 - fraction)))
            draw.line([pixels[i], pixels[i + 1]], fill=colour, width=stroke)
    for point in marks:
        if point.frame in ("base", "camera"):
            raise ValueError("a 3D base-frame point cannot be drawn without a camera projection; render it as text")
        x, y = point.coords[0] / 1000 * width, point.coords[1] / 1000 * height
        radius = 2 * stroke
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], outline=(255, 0, 0), width=stroke)
    return image


def _point_text(point: TargetPoint, point_2d_format: str) -> str:
    arm = "" if point.label is None else f", {point.label}"
    if point.frame == "camera" or (point.frame == "base" and len(point.coords) != 3):
        raise ValueError("this format writes 3D base positions; 3D poses need harness.slot_format 'fixed'")
    if point.frame == "base":
        x, y, z = point.coords
        return f"Target point (base, m{arm}): ({x:.2f}, {y:.2f}, {z:.2f})"
    u, v = point.coords
    if point_2d_format == "qwen3vl":
        payload = [{"point_2d": [round(u), round(v)], "label": point.label or "target"}]
        return f"Target point: {json.dumps(payload)}"
    return f"Target point ({point.frame}, 0-1000{arm}): ({u:.0f}, {v:.0f})"


def _shrink(image: Image.Image, longest_side: int) -> Image.Image:
    """Copy scaled down (never up) so that its longest side is at most `longest_side` pixels."""
    image = image.copy()
    image.thumbnail((longest_side, longest_side))
    return image
