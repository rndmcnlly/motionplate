"""Motion plate renderer. All intermediate images use OpenCV's BGR convention."""

import itertools

import cv2 as cv
import numpy as np


def byte(a):
    return np.clip(a, 0, 255).round().astype("uint8")


def time_knots(depth, n):
    # Leave room for the first and last labels, including two-digit numbers.
    margin = 11 if depth == 288 else 7
    return np.rint(np.linspace(margin, depth - 1 - margin, n)).astype(int)


def dense_slits(frames, cuts, dy, dx, factor=8):
    """Bidirectional motion interpolation. Reduce each new view immediately."""
    h, w = frames.shape[1:3]
    a = frames.astype("f")
    weight = 1 + np.minimum(np.std(a.mean(3), axis=0) / 9, 6)
    del a
    # OpenCV reductions keep the inner loop in native code.
    wx = np.repeat(weight[..., None], 3, axis=2)
    norm = [cv.reduce(wx, d, cv.REDUCE_SUM).reshape(-1, 3) for d in (0, 1)]

    def project(f):
        fw = cv.multiply(f, wx, dtype=cv.CV_32F)
        return np.vstack([cv.reduce(fw, d, cv.REDUCE_SUM).reshape(-1, 3) / norm[d] for d in (0, 1)])

    source = np.stack([project(f) for f in frames])
    n = len(frames)
    dense = np.empty(((n - 1) * factor + 1, w + h, 3), "f")
    dense[::factor] = source
    gray = [
        cv.cvtColor(cv.resize(f, (w // 2, h // 2), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
        for f in frames
    ]
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grid = np.indices((h, w), dtype="f")[::-1].transpose(1, 2, 0).copy()

    def warp(f, flow, t):
        return cv.remap(
            f,
            cv.addWeighted(grid, 1, flow, -t, 0),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )

    for i in range(n - 1):
        if i + 1 in cuts:
            dense[i * factor + 1 : (i + 1) * factor] = source[i]
            continue
        fwd = cv.resize(dis.calc(gray[i], gray[i + 1], None), (w, h)) * 2
        bwd = cv.resize(dis.calc(gray[i + 1], gray[i], None), (w, h)) * 2
        for j in range(1, factor):
            t = j / factor
            left = warp(frames[i], fwd, t)
            right = warp(frames[i + 1], bwd, 1 - t)
            line = project(cv.addWeighted(left, 1 - t, right, t, 0))
            dense[i * factor + j] = line

    def render(p, depth):
        # Contrast calibrated solely on observations. Never interpolate across edits.
        low = cv.GaussianBlur(p, (81, 1), 14)
        p = p + 1.6 * (p - low) + 0.9 * (p - p[::factor].mean(0))
        knots = time_knots(depth, n)
        t = np.interp(np.arange(depth), knots, np.arange(n) * factor)
        for k in cuts:
            t[knots[k - 1] : knots[k]] = (k - 1) * factor
        i = t.astype(int)
        mix = (t - i).astype("f")[:, None, None]
        return byte(p[i] * (1 - mix) + p[np.minimum(i + 1, len(p) - 1)] * mix)

    return render(dense[:, :w], dy), render(dense[:, w:], dx).transpose(1, 0, 2).copy()


def align(frames, indices):
    # Backward sampling maps: for every reference pixel, where was it at t?
    h, w = frames.shape[1:3]
    grid = np.indices((h, w), dtype="f")[::-1].transpose(1, 2, 0)
    gray = [
        cv.cvtColor(cv.resize(f, (w // 2, h // 2), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
        for f in frames
    ]
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    mid = len(frames) // 2
    ref = frames[mid].astype("f")
    total, weight = ref * 2, np.full((h, w, 1), 2, "f")
    maps = {mid: np.zeros_like(grid)}
    for step in (-1, 1):
        i = mid
        while i + step in indices:
            j = i + step
            pair = cv.resize(dis.calc(gray[i], gray[j], None), (w, h)) * 2
            maps[j] = maps[i] + cv.remap(
                pair, grid + maps[i], None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
            )
            i = j
    for i in indices:
        if i == mid:
            continue
        coords = grid + maps[i]
        warped = cv.remap(
            frames[i], coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101
        ).astype("f")
        # Downweight mismatches, occlusions and less detailed observations.
        confidence = np.exp(-np.mean((warped - ref) ** 2, 2) / 260)
        confidence *= ((coords >= 0) & (coords < [w, h])).all(2)
        detail = np.abs((warped - cv.GaussianBlur(warped, (5, 5), 1)).mean(2))
        k = (confidence * (0.25 + np.minimum(detail / 7, 2)))[:, :, None]
        total += k * warped
        weight += k
    fused = total / weight
    fused += 0.45 * (fused - cv.GaussianBlur(fused, (5, 5), 1))
    return byte(fused), maps


def separate(maps, mid):
    """Estimate screen drift on a distributed grid. Retain excursion, not just endpoints."""
    h, w = maps[mid].shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype("f")
    xy = np.stack([x, y], 2)
    sample = np.s_[8::16, 8::16]
    p = xy[sample].reshape(-1, 2)
    local = {}
    support = []
    for t, d in maps.items():
        if t == mid:
            local[t] = d
            continue
        m, mask = cv.estimateAffinePartial2D(
            p, p + d[sample].reshape(-1, 2), ransacReprojThreshold=3
        )
        if m is None:
            return maps, 0.0
        support.append(mask.mean())
        m = m.astype("f") - np.eye(2, 3, dtype="f")
        local[t] = d - cv.transform(xy, m)
    return local, min(support, default=0.0)


def strength(maps):
    # Peak distance from the reference, including a return to the starting pose.
    return np.maximum.reduce([cv.magnitude(*cv.split(v)) for v in maps.values()])


def evidence(frames, maps, local, peak):
    """Which warp better reconstructs the reference? Use nearby frames to limit occlusion."""
    mid = len(frames) // 2
    ref = frames[mid]
    grid = np.indices(ref.shape[:2], dtype="f")[::-1].transpose(1, 2, 0)
    vote = np.zeros_like(peak)
    count = np.zeros_like(peak)
    for i in sorted((j for j in maps if j != mid), key=lambda j: abs(j - mid))[:6]:
        xy = grid + maps[i]
        bg = xy - local[i]

        def error(p, frame=frames[i]):
            sample = cv.remap(frame, p, None, cv.INTER_LINEAR)
            return cv.blur(cv.absdiff(sample, ref).mean(2, dtype="f"), (3, 3))

        e, b = error(xy), error(bg)
        valid = (
            (bg >= 0)
            & (bg < [ref.shape[1], ref.shape[0]])
            & (xy >= 0)
            & (xy < [ref.shape[1], ref.shape[0]])
        ).all(2)
        vote += valid * np.clip((b - e) / (e + b + 8), -1, 1)
        count += valid
    prior = np.clip((peak - 2) / 6, 0, 1)
    return prior * np.clip(0.48 + 1.6 * vote / np.maximum(1, count), 0.12, 1)


def rose_bins(angle, size, peak, alpha):
    """36 clockwise sectors, centered on multiples of 10 degrees from right."""
    valid = (alpha > 0.5) & (size > 3) & (size > 0.35 * peak)
    pos = angle[valid] / 10
    i = np.floor(pos).astype(int)
    f = pos - i
    weight = alpha[valid]
    hist = np.bincount(i % 36, weight * (1 - f), minlength=36) + np.bincount(
        (i + 1) % 36, weight * f, minlength=36
    )
    # Don't magnify a few stray flow vectors into a dominant direction.
    if hist.sum() < 0.001 * angle.size:
        hist.fill(0)
    return hist


def rose(img, drift, reliable, hist):
    # Supersample the small glyph. A dark backing separates white bars from
    # the scene. Positive y points down in both the wheel and the image.
    h, _w = img.shape[:2]
    r = min(h // 2 - 1, max(28, round(h * 0.245)))
    side = 2 * r + 1
    yy, xx = np.mgrid[-160:161, -160:161].astype("f")
    radius, theta = cv.cartToPolar(xx, yy, angleInDegrees=True)
    face = np.full((321, 321, 3), 18, np.uint8)
    wheel = cv.cvtColor(
        byte(np.dstack([theta / 2, np.full_like(theta, 210), np.full_like(theta, 245)])),
        cv.COLOR_HSV2BGR,
    )
    band = (radius >= 64) & (radius < 88)
    face[band] = wheel[band]
    if hist.max() > 0:
        sector = ((theta + 5) // 10).astype(int) % 36
        height = 56 * np.sqrt(hist / hist.max())
        face[(radius >= 96) & (radius < 96 + height[sector]) & ((theta + 5) % 10 < 8.5)] = 255
    n = np.linalg.norm(drift)
    if not reliable:
        cv.putText(face, "?", (128, 199), 0, 3.4, (255, 255, 255), 10, cv.LINE_AA)
    elif n < 3:
        cv.circle(face, (160, 160), 12, (255, 255, 255), -1)
    else:
        d = drift * (47 / n)
        cv.arrowedLine(
            face,
            tuple(np.rint(160 - d).astype(int)),
            tuple(np.rint(160 + d).astype(int)),
            (255, 255, 255),
            10,
            cv.LINE_AA,
            tipLength=0.4,
        )
    patch = img[-side:, -side:]
    alpha = cv.resize((radius < 159).astype("f"), (side, side), interpolation=cv.INTER_AREA)[
        ..., None
    ]
    patch[:] = byte(
        patch * (1 - alpha) + alpha * cv.resize(face, (side, side), interpolation=cv.INTER_AREA)
    )


def relief(maps, frames, w, h):
    mid = len(frames) // 2
    ref = frames[mid]
    local, fit = separate(maps, mid)
    reliable = fit >= 0.35
    field = local if reliable else maps

    def net(d):
        return d[max(d)] - d[min(d)]

    v = net(field)
    peak = strength(field)
    alpha = evidence(frames, maps, local, peak) if reliable else np.clip((peak - 2) / 6, 0, 1)
    # Keep texture under the tint. Near-returning paths become white.
    lum = cv.cvtColor(ref, cv.COLOR_BGR2GRAY).astype("f")
    size, angle = cv.cartToPolar(*cv.split(v), angleInDegrees=True)
    hsv = byte(np.dstack([angle / 2, 210 * np.minimum(1, size / (peak + 0.01)), 125 + 0.48 * lum]))
    color = cv.cvtColor(hsv, cv.COLOR_HSV2BGR)
    img = byte((0.47 * lum + 10)[:, :, None] * (1 - alpha[:, :, None]) + color * alpha[:, :, None])
    img = cv.resize(img, (w, h), interpolation=cv.INTER_AREA)
    # The single vector is center drift in screen coordinates, not camera direction.
    drift = (net(maps) - net(local))[ref.shape[0] // 2, ref.shape[1] // 2]
    rose(img, drift, reliable, rose_bins(angle, size, peak, alpha))
    return img, reliable


def displacement(strip, n):
    """Change centroid in one projection, meaningful for a single isolated mover."""
    rows = strip[time_knots(len(strip), n)].astype("f")
    distance = np.linalg.norm(rows - np.median(rows, axis=0), axis=2)
    weight = np.maximum(distance - 10, 0) ** 2
    mass = weight.sum(1)
    if mass.min() < 100:
        return 0
    center = weight @ np.arange(strip.shape[1]) / mass
    return round(center[-1] - center[0])


def render(frames, measure=False):
    """Render a 1152×648 observation from 2–12 letterboxed 864×486 frames."""
    n = len(frames)
    if not 2 <= n <= 12 or frames.shape[1:] != (486, 864, 3):
        raise ValueError("expected 2 to 12 BGR frames at 864×486")
    delta = np.array([cv.absdiff(a, b).mean() for a, b in itertools.pairwise(frames)])
    cuts = np.flatnonzero(delta > max(35, 3 * np.median(delta) if n > 3 else 35)) + 1
    mid = n // 2
    lo = max([0] + [int(i) for i in cuts if i <= mid])
    hi = min([n] + [int(i) for i in cuts if i > mid])
    still, maps = align(frames, range(lo, hi))
    corner, fit = relief(maps, frames, 288, 162)
    bottom, right = dense_slits(frames, cuts, 162, 288)
    meta = {
        "anchor": mid + 1,
        "cut_candidates": (cuts + 1).tolist(),
        "relief_frames": [lo + 1, hi],
        "background_fit": bool(fit),
        "intermediate_views": 7 * (n - 1 - len(cuts)),
    }
    if measure and not len(cuts) and n >= 4:
        dx, dy = displacement(bottom, n), displacement(right.transpose(1, 0, 2), n)
        meta["estimated_change_xy"] = [dx, dy]
        cv.rectangle(still, (258, 10), (606, 57), (15, 15, 15), -1)
        cv.putText(
            still, f"X {dx:+d}   Y {dy:+d}", (285, 44), 0, 0.97, (255, 255, 255), 2, cv.LINE_AA
        )
    # Place rulers outside the projections' feature extraction path.
    for i, (x, y) in enumerate(zip(time_knots(288, n), time_knots(162, n))):
        if i in cuts:
            bottom[y - 1 : y + 2] = (0, 200, 255)
            right[:, x - 1 : x + 2] = (0, 200, 255)
        for strip, pt in [
            (bottom, (2, max(10, min(159, y + 4)))),
            (right, (x - (9 if i >= 9 else 5), 14)),
        ]:
            for color, width in [(0, 3), (255, 1)]:
                cv.putText(strip, str(i + 1), pt, 0, 0.41, (color,) * 3, width, cv.LINE_AA)
        bottom[y : y + 2, -12:] = 255
        right[-12:, x : x + 2] = 255
    for strip, a, b in [(bottom, (28, 8), (28, 153)), (right, (10, 24), (278, 24))]:
        for color, width in [(0, 4), (255, 2)]:
            cv.arrowedLine(strip, a, b, (color,) * 3, width, cv.LINE_AA, tipLength=0.055)
    return np.vstack([np.hstack([still, right]), np.hstack([bottom, corner])]), meta
