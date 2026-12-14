"""Local, visual-only video observations. All times are seconds from video start."""

import itertools
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import av
import cv2 as cv
import numpy as np

from .encoder import render

View = Literal["motion", "frames"]
LEGEND = (
    "Main image: motion-aligned middle sample. Bottom strip: x position, time down. "
    "Right strip: y position, time right. Numbers index retained samples, not seconds. "
    "Between ticks motion is inferred. Gold rules flag possible cuts. "
    "Inset hues show net motion relative to the background; rim keys direction, "
    "white bars show prevalence. Center arrow is background image drift; dot steady, "
    "? means weak fit and screen motion instead. Optional X/Y estimates are in plate pixels: "
    "+X right, +Y down. Use only for one mover against a still background."
)


@dataclass(frozen=True)
class Observation:
    metadata: dict
    png: bytes


def encode(a):
    ok, data = cv.imencode(".png", a)
    if not ok:
        raise ValueError("Could not encode observation")
    return data.tobytes()


def _open(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Not a local file: {path}")
    # Only open a single media file, not playlists referencing other files.
    container = av.open(
        str(path.resolve()),
        options={
            "protocol_whitelist": "file",
            "format_whitelist": "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,gif",
        },
    )
    if not container.streams.video:
        container.close()
        raise ValueError("No video stream")
    return container


def info(v):
    s = v.streams.video[0]
    duration = (
        float(s.duration * s.time_base)
        if s.duration
        else (v.duration / av.time_base if v.duration else None)
    )
    return {
        "width": s.width,
        "height": s.height,
        "duration": duration,
        "fps": float(s.average_rate) if s.average_rate else None,
        "has_audio": bool(v.streams.audio),
    }


def inspect(path):
    """Return properties of the first video stream."""
    with _open(path) as v:
        return info(v)


def _fit(frame, crop, motion):
    if crop:
        x, y, w, h = crop
        frame = frame.to_ndarray(format="bgr24")[y : y + h, x : x + w]
    else:
        w, h = frame.width, frame.height
    scale = min(864 / w, 486 / h) if motion else min(1, 1536 / max(w, h))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    pixels = (
        cv.resize(frame, size, interpolation=cv.INTER_AREA)
        if crop
        else frame.reformat(width=size[0], height=size[1], format="bgr24").to_ndarray()
    )
    if not motion:
        return pixels
    a = np.zeros((486, 864, 3), np.uint8)
    left, top = (864 - size[0]) // 2, (486 - size[1]) // 2
    a[top : top + size[1], left : left + size[0]] = pixels
    return a


def read(
    path,
    start: float = 0,
    end: float | None = None,
    observations: int = 1,
    view: View = "motion",
    crop: tuple[int, int, int, int] | None = None,
    measure: bool = False,
):
    """Yield observations of [start,end), one per nonempty time bin. Default 0.5s/bin."""
    if not 1 <= observations <= 32 or view not in ("motion", "frames"):
        raise ValueError("Use 1–32 observations and view motion or frames")
    if end is None:
        end = start + 0.5 * observations
    if not (0 <= start < end and math.isfinite(end)):
        raise ValueError("Need finite 0 <= start < end in seconds")
    if measure and view != "motion":
        raise ValueError("Measurement requires motion view")
    with _open(path) as v:
        s = v.streams.video[0]
        if crop is not None:
            x, y, w, h = crop
            if min(x, y) < 0 or min(w, h) < 1 or x + w > s.width or y + h > s.height:
                raise ValueError("Crop must be x y width height within the decoded frame")
        origin = s.start_time or 0
        if start:
            v.seek(origin + int(start / s.time_base), stream=s, backward=True)

        def samples():
            for frame in v.decode(s):
                if frame.pts is None:
                    raise ValueError("Missing video presentation timestamp")
                t = float((frame.pts - origin) * s.time_base)
                if t >= end:
                    break
                if t >= start:
                    yield t, frame

        it = samples()
        current = next(it, None)
        if current is None:
            raise ValueError("No frame starts in this interval; widen it or check the duration")
        edges = np.linspace(start, end, observations + 1).tolist()
        for i, (a, b) in enumerate(itertools.pairwise(edges)):
            # For long windows keep the nearest frames to twelve evenly spaced times.
            # Defer pixel conversion for frames we won't use.
            targets = np.linspace(a, b, 12) if view == "motion" else [(a + b) / 2]
            nearest = [None] * len(targets)
            small = []
            count = 0
            while current is not None and current[0] < b:
                count += 1
                if count <= 12:
                    small.append(current)
                elif count == 13:
                    small.clear()
                for j, target in enumerate(targets):
                    if nearest[j] is None or abs(current[0] - target) < abs(nearest[j][0] - target):
                        nearest[j] = current
                current = next(it, None)
            if not count:
                continue
            kept = small if small and view == "motion" else list(dict(nearest).items())
            motion = view == "motion" and len(kept) > 1
            meta = {
                "encoding": "motionplate/1",
                "index": i,
                "start": a,
                "end": b,
                "source_frames": count,
                "timestamps": [t for t, _ in kept],
                "view": "motion" if motion else "frames",
                "crop": crop,
            }
            if motion:
                img, extra = render(np.stack([_fit(f, crop, True) for _, f in kept]), measure)
                meta.update(extra)
            else:
                img = _fit(kept[0][1], crop, False)
            yield Observation(meta, encode(img))


def example(dx, dy):
    """A textured backdrop and a moving marker, generated without external media."""
    rng = np.random.default_rng(524)
    bg = cv.resize(rng.integers(20, 115, (24, 42, 3), dtype=np.uint8), (864, 486))
    frames = []
    for i in range(12):
        f = bg.copy()
        xy = (432 + dx * (i - 6) * 14, 243 + dy * (i - 6) * 14)
        cv.circle(f, xy, 32, (10, 151, 255), -1, cv.LINE_AA)
        cv.circle(f, xy, 22, (30, 40, 60), 3, cv.LINE_AA)
        frames.append(f)
    return np.stack(frames)


@lru_cache(maxsize=2)
def orient(measure=False):
    """A separate orientation image to reuse across reads."""
    card = np.full((736, 1152, 3), 20, np.uint8)
    for j, (dx, dy, word) in enumerate(
        [(-1, 0, "LEFT"), (0, 1, "DOWN"), (0, -1, "UP"), (1, 0, "RIGHT")]
    ):
        a, _ = render(example(dx, dy), measure)
        x, y = j % 2 * 576, j // 2 * 368
        card[y : y + 324, x : x + 576] = cv.resize(a, (576, 324), interpolation=cv.INTER_AREA)
        cv.putText(
            card,
            ("Bottom" if dx else "Right") + " strip: disk travels " + word,
            (x + 22, y + 353),
            0,
            0.7,
            (240, 240, 240),
            1,
            cv.LINE_AA,
        )
    return Observation({"encoding": "motionplate/1", "legend": LEGEND}, encode(card))
