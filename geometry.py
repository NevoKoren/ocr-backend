"""
Geometry stage: from a phone photo of a computer screen to a list of table cells.

Nothing here reads text. It only works out *where* things are:
  1. rectify   - find the monitor in the photo and flatten it (undo angle and perspective)
  2. normalize - remove glare, vignetting and the gray wash of a backlit screen
  3. grid      - find Excel's gridlines, which give exact row and column bands
  4. cells     - find which cells hold ink, and the tight box of that ink

Reading the text is the next stage's job, on small crops this stage hands over.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

MAX_SIDE = int(os.environ.get("MAX_SIDE", "3200"))   # larger photos are scaled down first: no OCR gain, a lot of RAM
WORK_TEXT_HEIGHT = 22    # larger text is scaled down to this letter height (area-averaging also kills fine moire)


@dataclass
class Cell:
    row: int
    col: int
    box: tuple            # x0, y0, x1, y1 of the ink, in the normalized image
    ink: float            # share of the cell covered by ink


@dataclass
class Table:
    image: np.ndarray                 # normalized gray image, dark text on white
    rows: list                        # [(y0, y1)] top to bottom
    cols: list                        # [(x0, x1)] RIGHT to LEFT, as the sheet reads
    cells: dict = field(default_factory=dict)   # (row, col) -> Cell
    method: str = ""
    notes: list = field(default_factory=list)


# ---------------------------------------------------------------- loading

def load_gray(data: bytes) -> np.ndarray:
    """Decode, apply the phone's EXIF rotation, keep gray only (a third of the memory)."""
    from io import BytesIO
    from PIL import Image, ImageOps

    with Image.open(BytesIO(data)) as im:
        im = ImageOps.exif_transpose(im)
        im.draft("L", (MAX_SIDE, MAX_SIDE))      # JPEG: decode at reduced size directly
        im = im.convert("L")
        w, h = im.size
        scale = min(1.0, MAX_SIDE / max(w, h))
        if scale < 1:
            im = im.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
        return np.asarray(im).copy()


# ---------------------------------------------------------------- 1. rectify

def _order_quad(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32)


def _quad_ok(q: np.ndarray, img_area: float) -> bool:
    if not cv2.isContourConvex(q.astype(np.int32)):
        return False
    a = cv2.contourArea(q)
    if not 0.12 * img_area < a < 0.985 * img_area:
        return False
    for i in range(4):
        p0, p1, p2 = q[i - 1], q[i], q[(i + 1) % 4]
        v1, v2 = p0 - p1, p2 - p1
        cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6))
        if abs(cos) > 0.45:          # corners must be roughly square (63..117 degrees)
            return False
    return True


def find_screen(gray: np.ndarray):
    """
    The monitor's visible area is the largest roughly-rectangular quadrilateral with strong edges
    (the bright screen meets the dark bezel). Document-scanner style: edges, contours, 4-point fits.
    Returns the 4 corners (tl, tr, br, bl) in full-image pixels, or None.
    """
    h, w = gray.shape
    k = 900 / max(h, w)
    small = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 2)
    area = small.shape[0] * small.shape[1]
    best, best_area = None, 0
    med = float(np.median(small))
    for lo_f, hi_f in ((0.66, 1.33), (0.4, 1.0), (0.25, 0.6)):
        edges = cv2.Canny(small, int(lo_f * med * 0.5), int(hi_f * med * 0.5) + 10)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
            hull = cv2.convexHull(c)
            peri = cv2.arcLength(hull, True)
            for eps in (0.01, 0.02, 0.03, 0.05):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4:
                    q = _order_quad(approx)
                    a = cv2.contourArea(q)
                    if a > best_area and _quad_ok(q, area):
                        best, best_area = q, a
                    break
    if best is None:
        return None
    q = best / k
    if not _real_edges(gray, q):
        return None
    return q


def _real_edges(gray: np.ndarray, q: np.ndarray) -> bool:
    """
    Is this outline really the edge of the screen? Just outside a true edge is the bezel or the
    desk: smooth, and usually darker than the screen. A side drawn through the spreadsheet itself
    has busy, bright cells right outside it. Every side must pass (a side beyond the photo's edge
    passes), and at least two must be real edges; otherwise we do not flatten - rotation is still
    straightened later.
    """
    h, w = gray.shape
    size = max(h, w)
    centre = q.mean(0)
    k = 0.5 if size > 1600 else 1.0                      # measure on a half-size copy: faster
    small = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k != 1 else gray
    grad = cv2.magnitude(cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3))
    grad = cv2.blur(grad, (5, 5))
    sh, sw = small.shape

    def at(img, p):
        x, y = p * k
        if 0 <= x < sw and 0 <= y < sh:
            return float(img[int(y), int(x)])
        return None

    real = 0
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        d = p1 - p0
        length = float(np.linalg.norm(d))
        if length < 30:
            return False
        nrm = np.array([-d[1], d[0]]) / length
        mid = (p0 + p1) / 2
        if np.dot(mid + nrm - centre, mid + nrm - centre) < np.dot(mid - nrm - centre, mid - nrm - centre):
            nrm = -nrm                                   # point outward
        g_out, g_in, b_out, b_in, total = [], [], [], [], 0
        for t in np.linspace(0.1, 0.9, 40):
            c = p0 + d * t
            for f in (0.006, 0.012, 0.018):              # just outside: bezel or desk
                total += 1
                v = at(grad, c + nrm * f * size)
                if v is not None:
                    g_out.append(v)
                    b_out.append(at(small, c + nrm * f * size))
            for f in (0.03, 0.05, 0.07, 0.09):           # inside: the screen's content
                v = at(grad, c - nrm * f * size)
                if v is not None:
                    g_in.append(v)
                    b_in.append(at(small, c - nrm * f * size))
        if len(g_out) < 0.3 * total:
            continue                                     # the photo ends here: fine
        if not g_in:
            return False
        busy = float(np.median(g_out)) / (float(np.mean(g_in)) + 1e-6)
        dark = float(np.median(b_out)) / (float(np.percentile(b_in, 90)) + 1e-6)
        if busy < 0.55 or (busy < 0.8 and dark < 0.62):
            real += 1
        else:
            return False                                 # sheet content just outside: not the edge
    return real >= 2


def trim_dark_border(img: np.ndarray) -> np.ndarray:
    """
    The quad may be the bezel's outer rim, so a dark band can remain along an edge. A bezel ends in
    a sharp step from near-black to bright; vignetting only dims the screen gradually. So we cut
    at the sharpest step near each edge, and only when the outside of it is really dark.
    """
    h, w = img.shape
    step = 4
    col = np.percentile(img[::step], 75, axis=0).astype(np.float32)
    row = np.percentile(img[:, ::step], 75, axis=1).astype(np.float32)

    def cut(p):
        n = len(p)
        ref = float(np.median(p))
        k = max(4, n // 300)
        lim = n // 8
        best = 0
        best_s = 0.0
        for x in range(k, lim):
            outer, inner = float(p[max(0, x - k):x].mean()), float(p[x:x + k].mean())
            s = inner - outer
            if s > best_s and outer < 0.5 * ref and inner > 1.6 * max(outer, 1.0):
                best, best_s = x, s
        if best and float(p[:best].mean()) < 0.55 * ref:
            return best + 3
        return 0

    x0, x1 = cut(col), w - cut(col[::-1])
    y0, y1 = cut(row), h - cut(row[::-1])
    return img[y0:y1, x0:x1]


def rectify(gray: np.ndarray):
    quad = find_screen(gray)
    if quad is None:
        return gray, False
    tl, tr, br, bl = quad
    width = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    height = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    M = cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [width, 0], [width, height], [0, height]]))
    flat = cv2.warpPerspective(gray, M, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return trim_dark_border(flat), True


# ---------------------------------------------------------------- 2. normalize

def normalize(gray: np.ndarray) -> np.ndarray:
    """
    Flatten the lighting: estimate the paper (screen-white) level everywhere with a max filter,
    and divide by it. Glare, vignetting and the backlight's gray wash all go away together.
    A light blur first takes the edge off moire, which lives at the finest scale.
    """
    g = cv2.GaussianBlur(gray, (0, 0), 0.8)
    bg = cv2.dilate(g, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    bg = cv2.medianBlur(bg, 31)
    norm = cv2.divide(g, bg, scale=255)
    # stretch: the darkest text to black
    lo = np.percentile(norm, 0.5)
    norm = cv2.convertScaleAbs(norm, alpha=255.0 / max(1, 255 - lo), beta=-lo * 255.0 / max(1, 255 - lo))
    return norm


def deskew(norm: np.ndarray) -> np.ndarray:
    """Residual rotation (no screen found, or a slightly off quad): measured on gridlines and text rows."""
    inv = 255 - norm
    h, w = inv.shape
    edges = cv2.threshold(inv, 40, 255, cv2.THRESH_BINARY)[1]
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, threshold=200, minLineLength=w // 6, maxLineGap=8)
    if lines is None:
        return norm
    angles = []
    for x0, y0, x1, y1 in lines.reshape(-1, 4):
        a = math.degrees(math.atan2(y1 - y0, x1 - x0))
        if abs(a) < 12:
            angles.append(a)
    if len(angles) < 3:
        return norm
    a = float(np.median(angles))
    if abs(a) < 0.15:
        return norm
    M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
    return cv2.warpAffine(norm, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)


# ---------------------------------------------------------------- 3. grid

def _peaks(profile: np.ndarray, min_gap: int, thr: float) -> list:
    """Local maxima above thr, at least min_gap apart (strongest win)."""
    p = cv2.GaussianBlur(profile.astype(np.float32).reshape(-1, 1), (1, 0), sigmaX=0, sigmaY=1.0).ravel()
    idx = [i for i in range(1, len(p) - 1) if p[i] >= thr and p[i] >= p[i - 1] and p[i] >= p[i + 1]]
    idx.sort(key=lambda i: -p[i])
    keep = []
    for i in idx:
        if all(abs(i - j) >= min_gap for j in keep):
            keep.append(i)
    return sorted(keep)


def line_masks(norm: np.ndarray, text_h: int):
    """Grayscale opening with long thin kernels keeps only long straight lines: gridlines, not letters."""
    inv = 255 - norm
    h, w = inv.shape
    lv = max(4 * text_h, h // 20)
    lh = max(8 * text_h, w // 12)
    # top-hat first: keep only *thin* dark structures. Moire from the screen's subpixel stripes
    # makes broad soft bands that an opening alone would take for lines.
    thin = max(5, text_h // 3) | 1
    thin_v = cv2.morphologyEx(inv, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (thin, 1)))
    thin_h = cv2.morphologyEx(inv, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, thin)))
    # average along the line's own direction (a faint line is weak per pixel but long), then
    # keep what stays dark over a long run: letters are short, gridlines are not
    # cells with a fill colour hide Excel's gray gridlines; such sheets often separate cells with
    # *white* borders instead. Thin bright lines count as gridlines too.
    thin_v = cv2.max(thin_v, cv2.morphologyEx(norm, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (thin, 1))))
    thin_h = cv2.max(thin_h, cv2.morphologyEx(norm, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, thin))))
    thin_v = cv2.blur(thin_v, (1, 9))
    thin_h = cv2.blur(thin_h, (9, 1))
    vert = cv2.morphologyEx(thin_v, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, lv)))
    horz = cv2.morphologyEx(thin_h, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (lh, 1)))
    return vert, horz


def ink_threshold(norm: np.ndarray, share: float = 0.3) -> int:
    """
    Halfway between the screen's white and the text's black. A fixed share of the contrast,
    not a local test: moire and noise ripple around the white level and never get that dark.
    """
    paper = float(np.percentile(norm, 60))
    dark = float(np.percentile(norm, 1.0))
    return int(paper - share * (paper - dark))


def text_mask(norm: np.ndarray, vert: np.ndarray, horz: np.ndarray, texture: float = 0.0,
              lenient: bool = False) -> np.ndarray:
    """Binary ink with the gridlines taken out. Strong moire: blur a little and demand more contrast."""
    lines = cv2.max(vert, horz)
    clean = cv2.add(norm, lines)          # lighten gridline pixels back toward white
    share = 0.3
    if texture > 6:
        clean = cv2.GaussianBlur(clean, (0, 0), 1.1)
        share = min(0.45, 0.3 + 0.025 * (texture - 6))
    thr = ink_threshold_map(clean, share) if lenient else ink_threshold(clean, share)
    t = (clean < thr).astype(np.uint8) * 255
    t = cv2.morphologyEx(t, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return t


def ink_threshold_map(img: np.ndarray, share: float = 0.3) -> np.ndarray:
    """
    Glare can wash one part of the photo out: text there is gray, not black. So the threshold is
    worked out region by region (between that region's white and its darkest text). A region with
    no real text in it (only moire or noise, so little contrast) keeps the whole-photo threshold.
    """
    h, w = img.shape
    glob = ink_threshold(img, share)
    g_range = float(np.percentile(img, 60) - np.percentile(img, 1.0))
    n_y, n_x = 6, 8
    tmap = np.full((n_y, n_x), float(glob), np.float32)
    for i in range(n_y):
        for j in range(n_x):
            tile = img[i * h // n_y:(i + 1) * h // n_y, j * w // n_x:(j + 1) * w // n_x]
            if tile.size < 400:
                continue
            paper = float(np.percentile(tile, 60))
            dark = float(np.percentile(tile, 1.0))
            if paper - dark >= 0.45 * g_range:
                tmap[i, j] = max(glob, paper - share * (paper - dark))   # only ever more lenient
    tmap = cv2.GaussianBlur(tmap, (3, 3), 0)
    return cv2.resize(tmap, (w, h), interpolation=cv2.INTER_LINEAR)


def drop_specks(tmask: np.ndarray, text_h: int) -> np.ndarray:
    """
    Keep only letters. Long straight runs of 'ink' are gridlines (a faint one can cross the ink
    threshold), and blobs far smaller than a letter are moire or noise.
    """
    h, w = tmask.shape
    long_h = cv2.morphologyEx(tmask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(6 * text_h, w // 15), 1)))
    long_v = cv2.morphologyEx(tmask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3 * text_h, h // 20))))
    lines = cv2.dilate(cv2.max(long_h, long_v), np.ones((3, 3), np.uint8))
    tmask = cv2.subtract(tmask, lines)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(tmask, 8)
    small = stats[:, cv2.CC_STAT_AREA] < max(6, int(0.04 * text_h * text_h))
    small[0] = False
    out = tmask.copy()
    out[small[labels]] = 0
    return out


def estimate_text_height(norm: np.ndarray) -> int:
    """Median height of letter-sized blobs: sets every other scale."""
    t = (norm < ink_threshold(norm)).astype(np.uint8)
    t = cv2.morphologyEx(t, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(t, 8)
    hs = [s[3] for s in stats[1:] if 6 <= s[3] <= 160 and 2 <= s[2] <= 160 and s[4] >= 15 and s[3] < 4 * s[2] + 10]
    if len(hs) < 20:
        return 20
    return int(np.percentile(hs, 70))     # short letters (yod, vav) and dots pull the median down


def texture_level(norm: np.ndarray) -> float:
    """How much fine ripple (moire, sensor noise) sits on the white background."""
    f = norm.astype(np.float32)
    hp = f - cv2.GaussianBlur(f, (0, 0), 2.5)
    bgmask = cv2.erode((norm > ink_threshold(norm)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    v = hp[bgmask]
    if v.size < 1000:
        return 0.0
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def _bands(lines: list, lo: int, hi: int, min_size: int) -> list:
    pts = [lo] + [p for p in lines if lo < p < hi] + [hi]
    return [(a, b) for a, b in zip(pts[:-1], pts[1:]) if b - a >= min_size]


def _row_pitch(profile: np.ndarray, text_h: int) -> float:
    """Excel rows share one height: the profile repeats. Autocorrelation finds the period."""
    p = profile.astype(np.float64) - cv2.GaussianBlur(profile.astype(np.float32).reshape(-1, 1), (1, 0), sigmaX=0, sigmaY=4 * text_h).ravel()
    lo, hi = max(6, int(1.1 * text_h)), int(5 * text_h)
    if hi >= len(p) // 2:
        return 0.0
    ac = [float(np.dot(p[:-lag], p[lag:])) / (len(p) - lag) for lag in range(lo, hi)]
    lag = lo + int(np.argmax(ac))
    # a period's multiples correlate too: prefer the shortest period that is nearly as strong
    for div in (3, 2):
        sub = int(round(lag / div))
        if sub >= lo:
            win = range(max(lo, sub - 2), min(hi, sub + 3))
            best_sub = max(win, key=lambda L: ac[L - lo])
            if ac[best_sub - lo] >= 0.5 * ac[lag - lo]:
                lag = best_sub
                break
    # sub-pixel refinement
    if lo < lag < hi - 1:
        a, b, c = ac[lag - lo - 1], ac[lag - lo], ac[lag - lo + 1]
        d = (a - 2 * b + c)
        if d != 0:
            return lag + 0.5 * (a - c) / d
    return float(lag)


def _gap_pitch(cands: list, text_h: int):
    """The most common distance between neighbouring line candidates is the row height."""
    gaps = np.diff(cands)
    gaps = gaps[(gaps >= 1.1 * text_h) & (gaps <= 5 * text_h)]
    if len(gaps) == 0:
        return 0.0, 0
    best, support = 0.0, 0
    for g in gaps:
        close = gaps[np.abs(gaps - g) <= 0.12 * g]
        if len(close) > support:
            best, support = float(np.mean(close)), len(close)
    return best, support


def _lattice(cands: list, strength: np.ndarray, pitch: float, length: int) -> list:
    """Walk a regular lattice from the strongest candidate, snapping to real lines where they are."""
    if not cands or pitch <= 0:
        return []
    seed = max(cands, key=lambda y: strength[y])
    snap = 0.22 * pitch
    out = [float(seed)]
    for direction in (1, -1):
        pos = float(seed)
        while True:
            pos += direction * pitch
            if not 0 <= pos < length:
                break
            near = [c for c in cands if abs(c - pos) <= snap]
            if near:
                pos = float(min(near, key=lambda c: abs(c - pos)))
            out.append(pos)
    return sorted(int(round(y)) for y in out)


def _ink_profile(tmask: np.ndarray, axis: int, sigma: float) -> np.ndarray:
    p = (tmask > 0).sum(axis).astype(np.float32)
    return cv2.GaussianBlur(p.reshape(-1, 1), (1, 0), sigmaX=0, sigmaY=max(0.8, sigma)).ravel()


def _ink_pitch(ink: np.ndarray, text_h: int) -> float:
    """Text rows repeat at the row height: the autocorrelation of the ink profile peaks there."""
    p = ink.astype(np.float64)
    p = p - cv2.GaussianBlur(ink.astype(np.float32).reshape(-1, 1), (1, 0), sigmaX=0, sigmaY=6 * text_h).ravel()
    lo, hi = max(6, int(1.15 * text_h)), int(5 * text_h)
    if hi >= len(p) // 2 or lo >= hi:
        return 0.0
    ac = np.array([float(np.dot(p[:-lag], p[lag:])) / (len(p) - lag) for lag in range(lo, hi)])
    if ac.max() <= 0:
        return 0.0
    i = int(np.argmax(ac))
    # a period's multiples correlate too (rows that look alike every other row): prefer the
    # shortest period that is nearly as strong
    for div in (3, 2):
        sub = int(round((lo + i) / div))
        if sub >= lo:
            j = max(range(max(0, sub - lo - 2), min(len(ac), sub - lo + 3)), key=lambda x: ac[x])
            if ac[j] >= 0.5 * ac[i]:
                i = j
                break
    lag = lo + i
    if 0 < i < len(ac) - 1:
        a_, b_, c_ = ac[i - 1], ac[i], ac[i + 1]
        d = a_ - 2 * b_ + c_
        if d != 0:
            return lag + 0.5 * (a_ - c_) / d
    return float(lag)


def find_rows(tmask: np.ndarray, horz: np.ndarray, text_h: int):
    """
    Row boundaries. The row height (pitch) is measured twice: from the gridlines' spacing and from
    the text lines' own periodicity; when they disagree, the text wins (it is what we read).
    Then the boundaries are walked one row at a time, each placed at the emptiest spot near where
    the previous one predicts it, so small errors in the pitch never pile up on long tables.
    """
    h = tmask.shape[0]
    hp = horz.astype(np.float32).mean(1)
    base = float(np.median(hp))
    cands = _peaks(hp, min_gap=max(3, int(0.6 * text_h)), thr=1.5 * base + 0.8)
    grid_pitch, support = _gap_pitch(cands, text_h)
    ink = _ink_profile(tmask, 1, 1.0)
    text_pitch = _ink_pitch(ink, text_h)
    multiple = text_pitch and grid_pitch and any(abs(text_pitch - m * grid_pitch) <= 0.08 * text_pitch for m in (2, 3))
    if support >= 4 and (not text_pitch or abs(grid_pitch - text_pitch) <= 0.12 * text_pitch
                         or (multiple and support >= 8)):
        pitch = grid_pitch
    else:
        pitch, support = text_pitch, 0
    if not pitch:
        return [], 0.0, 0
    on = np.nonzero(ink > 0.5)[0]
    if len(on) == 0:
        return [], pitch, support
    lo, hi = max(0, int(on[0] - pitch)), min(h - 1, int(on[-1] + pitch))
    # phase: the lattice offset that cuts through the least ink
    best, best_score = 0.0, None
    for phase in np.arange(0, pitch, 0.5):
        ys = np.arange(lo + phase, hi, pitch).astype(int)
        s = float(ink[ys].sum())
        if best_score is None or s < best_score:
            best, best_score = phase, s
    # seed at the emptiest lattice point near the densest text, then walk both ways
    reach = max(2, int(0.25 * pitch))

    def settle(y):
        a, b = max(0, int(y) - reach), min(h, int(y) + reach + 1)
        seg = ink[a:b]
        m = float(seg.min())
        spots = [a + i for i in np.nonzero(seg <= m + 0.5)[0]]
        near_line = [s for s in spots if any(abs(s - c) <= 1 for c in cands)]
        return int(min(near_line or spots, key=lambda s: abs(s - y)))

    dense = int(on[len(on) // 2])
    k = round((dense - (lo + best)) / pitch)
    seed = settle(lo + best + k * pitch)
    lines = [seed]
    for direction in (1, -1):
        y = seed
        while True:
            nxt = y + direction * pitch
            if nxt < lo or nxt > hi:
                break
            y = settle(nxt)
            # keep the walk on the lattice: a settle may not wander more than a quarter row
            lines.append(y)
    return sorted(set(lines)), pitch, support


def find_cols(tmask: np.ndarray, vert: np.ndarray, rows: list, text_h: int):
    """
    Column boundaries from two kinds of evidence:
      - gutters: x ranges that text never crosses (in the rows of the table)
      - gridlines, *confirmed* in rows that hold no text at all: those may split columns whose
        texts nearly touch. An unconfirmed "line" may just be the gap at the same '/' or ':'
        in a column of identical dates or times, so it is never trusted on its own.
    """
    h, w = tmask.shape
    if len(rows) < 2:
        return [0, w], []
    band_rows = list(zip(rows[:-1], rows[1:]))
    join = max(3, int(0.6 * text_h))         # bridges word spaces, colons and slashes
    solid = tmask
    occ = np.zeros(w, np.int32)
    raw = np.zeros(w, np.int32)
    empty_rows, text_rows_idx = [], []
    for i, (a, b) in enumerate(band_rows):
        m = max(1, (b - a) // 8)                # stay off the row's own border lines
        hit = solid[a + m:b - m].max(0) > 0
        if not hit.any():
            empty_rows.append(i)
            continue
        text_rows_idx.append(i)
        raw += hit
        occ += cv2.dilate(hit.astype(np.uint8).reshape(1, -1), np.ones((1, join), np.uint8)).ravel() > 0
    n = max(1, len(text_rows_idx))
    tol = max(0, int(0.15 * n))                 # ribbon and title rows may cross a gutter
    free = raw <= tol
    runs = []
    x = 0
    while x < w:
        if free[x]:
            s = x
            while x < w and free[x]:
                x += 1
            runs.append((s, x))
        x += 1
    y0, y1 = rows[0], rows[-1]
    vp = vert[y0:y1].astype(np.float32).mean(0)
    vbase = float(np.median(vp))
    vlines = _peaks(vp, min_gap=max(4, int(1.2 * text_h)), thr=1.6 * vbase + 0.8)
    confirmed = []
    # empty rows *inside or below* the text block: the sheet itself (above it is the ribbon,
    # whose button outlines are vertical lines too)
    if text_rows_idx:
        start = text_rows_idx[len(text_rows_idx) // 4]
        empty_rows = [band_rows[i] for i in empty_rows if i > start]
    else:
        empty_rows = []
    if len(empty_rows) >= 3:
        ev = np.concatenate([vert[a:b] for a, b in empty_rows], axis=0).astype(np.float32).mean(0)
        ebase = float(np.median(ev))
        confirmed = [v for v in vlines if ev[max(0, v - 1):v + 2].max() > 2.0 * ebase + 1.0]
    # a gutter between two columns is at least two cell paddings wide; the gap at a '/' or ':'
    # repeated in every row is narrower. Narrow gaps count only with a gridline in them.
    wide = max(join, int(0.9 * text_h))
    cuts = [(s, e) for s, e in runs if e - s >= wide or s == 0 or e == w
            or any(s <= v < e for v in vlines)]
    # or a gridline that shows in nearly every text row: moire bands and ribbon edges do not
    if len(text_rows_idx) >= 4:
        for v in vlines:
            if v in confirmed:
                continue
            seen = 0
            for i in text_rows_idx:
                a, b = band_rows[i]
                seg = vert[a:b, max(0, v - 1):v + 2].astype(np.float32).mean(0).max()
                if seg > 2.0 * vbase + 1.0:
                    seen += 1
            if seen >= 0.8 * len(text_rows_idx):
                confirmed.append(v)
    out = []
    for s, e in cuts:
        inside = [v for v in vlines if s <= v < e]
        out.append(min(inside, key=lambda v: abs(v - (s + e) / 2)) if inside else (s + e) // 2)
    for v in confirmed:
        if not any(s <= v < e for s, e in cuts) and raw[max(0, v - 1):v + 2].max() <= 0.1 * n:
            out.append(v)
    out = sorted(set([0] + out + [w]))
    merged = [out[0]]
    for c in out[1:]:
        if c - merged[-1] >= max(4, int(0.8 * text_h)):
            merged.append(c)
    if merged[-1] != w:
        merged[-1] = w
    return merged, vlines


def split_by_alignment(xs: list, tmask: np.ndarray, rows: list, text_h: int) -> list:
    """
    Two columns can merge when no gridline shows and their texts nearly meet. But every column
    has an alignment edge: Hebrew text starts at the cell's right edge, numbers at its left edge,
    in every row. An edge that many rows share, *inside* a column band, with more text beyond it,
    is a hidden column boundary.
    """
    if len(rows) < 3:
        return xs
    join = max(3, int(0.6 * text_h))
    tol = max(2, text_h // 4)
    bands = list(zip(rows[:-1], rows[1:]))
    new_cuts = []
    for x0, x1 in zip(xs[:-1], xs[1:]):
        if x1 - x0 < 4 * text_h:
            continue
        rights, lefts, nrows = [], [], 0
        segs_by_row = []
        for a, b in bands:
            m = max(1, (b - a) // 8)
            hit = tmask[a + m:b - m, x0:x1].max(0) > 0
            if not hit.any():
                continue
            hit = cv2.dilate(hit.astype(np.uint8).reshape(1, -1), np.ones((1, join), np.uint8)).ravel() > 0
            # segments [s, e) in band coordinates
            d = np.diff(np.r_[0, hit.astype(np.int8), 0])
            segs = list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))
            if len(segs) >= 2:
                segs_by_row.append(segs)
            nrows += 1
        if nrows < 3 or len(segs_by_row) < 0.5 * nrows:
            continue
        # gaps between neighbouring segments, and where each gap sits
        gaps = []
        min_gap = 0.9 * text_h            # narrower gaps are inside one value: a colon, a slash
        for segs in segs_by_row:
            for (s1, e1), (s2, e2) in zip(segs[:-1], segs[1:]):
                if s2 - e1 >= min_gap:
                    gaps.append((e1, s2))
        # a hidden boundary: many rows share the same right end of the left text (numbers start
        # there) or the same left... we test both edges of every gap
        best = None
        for edge_of in (1, 0):        # 1: the right text's start (Hebrew), 0: the left text's end
            pos = np.array([g[edge_of] for g in gaps])
            for p in np.unique(pos):
                support = int((np.abs(pos - p) <= tol).sum())
                if support >= max(3, 0.6 * nrows) and (best is None or support > best[0]):
                    best = (support, int(p), edge_of)
        if best is None:
            continue
        _, p, edge_of = best
        # cut in the middle of the gaps that share this edge
        mids = [(e1 + s2) / 2 for e1, s2 in gaps if abs((s2 if edge_of else e1) - p) <= tol]
        cut = x0 + int(np.median(mids))
        if x0 + text_h < cut < x1 - text_h:
            new_cuts.append(cut)
    return sorted(set(xs + new_cuts))


def text_rows(tmask: np.ndarray, text_h: int) -> list:
    """Fallback rows from ink alone: horizontal projection valleys."""
    prof = (tmask > 0).sum(1).astype(np.float32)
    prof = cv2.GaussianBlur(prof.reshape(-1, 1), (1, 0), sigmaX=0, sigmaY=max(1, text_h / 6)).ravel()
    on = prof > max(3, 0.08 * np.percentile(prof, 99))
    rows, start = [], None
    for y, v in enumerate(on):
        if v and start is None:
            start = y
        elif not v and start is not None:
            if y - start >= 0.5 * text_h:
                rows.append((start - text_h // 3, y + text_h // 3))
            start = None
    return rows


def text_cols(tmask: np.ndarray, rows: list, text_h: int) -> list:
    """Fallback columns: x ranges no text crosses in most rows (gutters between columns)."""
    h, w = tmask.shape
    gap = max(3, int(text_h * 0.9))
    cover = np.zeros(w, np.int32)
    for y0, y1 in rows:
        band = tmask[max(0, y0):y1]
        col = band.max(0) > 0
        col = cv2.dilate(col.astype(np.uint8).reshape(1, -1), np.ones((1, gap), np.uint8)).ravel() > 0
        cover += col
    occupied = cover > max(1, 0.15 * len(rows))
    cuts, x = [], 0
    while x < w:
        if not occupied[x]:
            s = x
            while x < w and not occupied[x]:
                x += 1
            cuts.append((s + x) // 2)
        x += 1
    cuts = sorted(set([0] + cuts + [w]))
    return cuts


# ---------------------------------------------------------------- 4. cells

def _fit_family(segs, vertical: bool, centre: float):
    """
    Lines of one family (columns or rows) seen in perspective all aim at one vanishing point, so
    their slope changes linearly with their position. Fit slope = a + b * position, robustly.
    Each segment gives (position where it crosses the centre line, slope, length).
    """
    pts = []
    for x0, y0, x1, y1 in segs:
        if vertical:
            if y1 == y0:
                continue
            s = (x1 - x0) / (y1 - y0)
            pos = x0 + s * (centre - y0)
        else:
            if x1 == x0:
                continue
            s = (y1 - y0) / (x1 - x0)
            pos = y0 + s * (centre - x0)
        pts.append((pos, s, float(np.hypot(x1 - x0, y1 - y0))))
    if len(pts) < 4:
        return None
    p = np.array(pts)
    keep = np.ones(len(p), bool)
    for _ in range(3):
        if keep.sum() < 4 or np.ptp(p[keep, 0]) < 1:
            return None
        b, a = np.polyfit(p[keep, 0], p[keep, 1], 1, w=np.sqrt(p[keep, 2]))
        res = np.abs(p[:, 1] - (a + b * p[:, 0]))
        mad = float(np.median(res[keep])) + 1e-4
        keep = res <= max(3 * mad, 0.004)
    if keep.sum() < 4:
        return None
    return float(a), float(b), float(p[keep, 0].min()), float(p[keep, 0].max())


def unkeystone(norm: np.ndarray, text_h: int) -> tuple:
    """
    Perspective from the sheet's own gridlines, for photos where the monitor's edges are not in
    view (the screen fills the frame) or were not trusted. The two outermost column lines and the
    two outermost row lines, as fitted, are mapped to a true rectangle.
    Returns (image, applied?).
    """
    h, w = norm.shape
    vert, horz = line_masks(norm, text_h)
    out = []
    for m, vertical in ((vert, True), (horz, False)):
        thr = max(6.0, float(np.percentile(m, 99.5)) * 0.35)
        b = (m > thr).astype(np.uint8) * 255
        segs = cv2.HoughLinesP(b, 1, np.pi / 720, threshold=60, minLineLength=max(5 * text_h, (h if vertical else w) // 8), maxLineGap=6)
        segs = [] if segs is None else [tuple(map(float, s)) for s in segs.reshape(-1, 4)]
        segs = [s for s in segs if (abs(s[2] - s[0]) < 0.35 * abs(s[3] - s[1])) == vertical]
        out.append(_fit_family(segs, vertical, h / 2 if vertical else w / 2))
    fv, fh = out
    if fv is None and fh is None:
        return norm, False
    # columns: x(y) = pos + (a + b*pos) * (y - h/2);  rows: y(x) = pos + (c + d*pos) * (x - w/2)
    a, b, xl, xr = fv if fv else (0.0, 0.0, w * 0.1, w * 0.9)
    c, d, yt, yb = fh if fh else (0.0, 0.0, h * 0.1, h * 0.9)
    # nothing to fix when the lines are already parallel
    spread_v = abs(b) * (xr - xl) * h
    spread_h = abs(d) * (yb - yt) * w
    if max(spread_v, spread_h) < 0.6 * text_h:
        return norm, False

    def col(pos):
        s = a + b * pos
        return lambda y: pos + s * (y - h / 2)

    def row(pos):
        s = c + d * pos
        return lambda x: pos + s * (x - w / 2)

    def meet(cx, ry):
        # x = cx(y), y = ry(x): two iterations converge for small slopes
        y = ry(w / 2)
        for _ in range(6):
            x = cx(y)
            y = ry(x)
        return [x, y]

    L, R, T, B = col(xl), col(xr), row(yt), row(yb)
    src = np.float32([meet(L, T), meet(R, T), meet(R, B), meet(L, B)])
    width = max(xr - xl, 1.0)
    height = max(yb - yt, 1.0)
    dst = np.float32([[xl, yt], [xl + width, yt], [xl + width, yt + height], [xl, yt + height]])
    M = cv2.getPerspectiveTransform(src, dst)
    # keep the whole photo in view
    corners = cv2.perspectiveTransform(np.float32([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]]), M).reshape(-1, 2)
    x0, y0 = corners.min(0)
    x1, y1 = corners.max(0)
    if (x1 - x0) * (y1 - y0) > 2.2 * w * h:
        return norm, False                       # a wild fit: leave the photo alone
    T_ = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    M = T_ @ M
    flat = cv2.warpPerspective(norm, M, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_CUBIC, borderValue=255)
    return flat, True


def _resize_to_text(norm: np.ndarray, text_h: int):
    k = min(1.0, WORK_TEXT_HEIGHT / max(6, text_h))
    k = max(0.35, k)
    if abs(k - 1) < 0.08:
        return norm, 1.0
    interp = cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC
    return cv2.resize(norm, None, fx=k, fy=k, interpolation=interp), k


def analyze(data: bytes, progress=lambda *_: None, keystone: bool = False) -> Table:
    gray = load_gray(data)
    progress(12, "מיישר את צילום המסך")
    flat, found = rectify(gray)
    del gray
    norm = normalize(flat)
    del flat
    norm = deskew(norm)
    th = estimate_text_height(norm)
    if keystone:
        norm, keystone = unkeystone(norm, th)
    norm, k = _resize_to_text(norm, th)
    th = max(8, int(round(th * k)))
    texture = texture_level(norm)
    progress(22, "מאתר את שורות ועמודות הטבלה")

    vert, horz = line_masks(norm, th)
    tmask = drop_specks(text_mask(norm, vert, horz, texture), th)
    # for finding text inside cells, a region-by-region threshold: glare can wash text to gray.
    # (Rows and columns are found on the strict mask: leniency there would close the gutters.)
    cell_mask = drop_specks(text_mask(norm, vert, horz, texture, lenient=True), th)
    hlines, pitch, support = find_rows(tmask, horz, th)
    xs, vlines = find_cols(tmask, vert, hlines, th)
    xs = split_by_alignment(xs, tmask, hlines, th)
    del vert, horz

    h, w = norm.shape
    notes = [f"screen_found={found}", f"keystone={keystone}", f"texture={texture:.1f}", f"text_h={th}", f"scale={k:.2f}",
             f"pitch={pitch:.1f}", f"pitch_from_gridlines={support >= 4}", f"vlines={len(vlines)}"]
    method = "gridlines+gutters" if support >= 4 else "gutters"
    rows = [(a, b) for a, b in zip(hlines[:-1], hlines[1:]) if b - a > 0.6 * pitch]
    # a row cut by the photo's edge is still worth reading if most of its text shows
    if hlines and pitch:
        if hlines[0] >= 0.45 * pitch and hlines[0] < 1.2 * pitch:
            rows.insert(0, (0, hlines[0]))
        if h - hlines[-1] >= 0.45 * pitch and h - hlines[-1] < 1.2 * pitch:
            rows.append((hlines[-1], h))
    cols = [(a, b) for a, b in zip(xs[:-1], xs[1:])]
    cols = sorted(cols, key=lambda c: -c[0])     # right to left

    table = Table(image=norm, rows=rows, cols=cols, method=method, notes=notes)
    for ri, (y0, y1) in enumerate(rows):
        for ci, (x0, x1) in enumerate(cols):
            pad = max(2, (y1 - y0) // 8)
            sub = cell_mask[y0 + pad:y1 - pad, x0 + 2:x1 - 2]
            if sub.size == 0:
                continue
            ink = float((sub > 0).mean())
            if ink < 0.006:
                continue
            ys, xs_ = np.nonzero(sub)
            # drop isolated specks: need a few pixels in a real character
            if len(xs_) < max(12, th * 1.2):
                continue
            bx0, bx1 = xs_.min() + x0 + 2, xs_.max() + x0 + 2
            by0, by1 = ys.min() + y0 + pad, ys.max() + y0 + pad
            if by1 - by0 < 0.35 * th:
                continue
            if ink > 0.7:                       # a solid block (a coloured cell, a logo): not text
                continue
            table.cells[(ri, ci)] = Cell(ri, ci, (int(bx0), int(by0), int(bx1), int(by1)), ink)
    _merge_overflow(table, cell_mask)
    return table


def _merge_overflow(table: Table, tmask: np.ndarray):
    """
    A long Hebrew name spills left into the next (empty) cell. When ink runs right up to a column
    boundary and continues on the other side, the left part belongs to the cell on the right.
    """
    for (ri, ci), cell in list(table.cells.items()):
        left = table.cells.get((ri, ci + 1))
        if left is None:
            continue
        x0 = table.cols[ci][0]
        if cell.box[0] - x0 <= 4 and table.cols[ci + 1][1] - left.box[2] <= 4:
            y0, y1 = table.rows[ri]
            seam = tmask[y0:y1, max(0, x0 - 3):x0 + 3]
            if (seam > 0).sum() > 3:
                cell.box = (left.box[0], min(cell.box[1], left.box[1]), cell.box[2], max(cell.box[3], left.box[3]))
                del table.cells[(ri, ci + 1)]


def crop(table: Table, cell: Cell, pad_frac=0.35) -> np.ndarray:
    """
    The cell's text with a white margin. Horizontally the whole cell (small end letters such as
    yod or a final nun are easily missed by an ink box); vertically the ink, padded.
    """
    x0, y0, x1, y1 = cell.box
    hgt = max(8, y1 - y0)
    p = int(max(3, pad_frac * hgt))
    h, w = table.image.shape
    rx0, rx1 = table.cols[cell.col]
    ry0, ry1 = table.rows[cell.row]
    side = int(max(6, 1.0 * hgt))          # small end letters (yod, final nun) sit outside thin ink boxes
    inset = 2
    cx0, cx1 = max(rx0 + inset, x0 - side), min(rx1 - inset, x1 + side)
    if x0 < rx0 or x1 > rx1:                # overflow-merged: follow the ink
        cx0, cx1 = max(0, x0 - side), min(w, x1 + side)
    cy0, cy1 = max(ry0 + 1, y0 - p), min(ry1 - 1, y1 + p)
    c = table.image[cy0:cy1, cx0:cx1].copy()
    # gridline remnants at the very edges would read as "|" or "1"
    edge = 3
    c[:, :edge] = np.maximum(c[:, :edge], 235)
    c[:, -edge:] = np.maximum(c[:, -edge:], 235)
    return cv2.copyMakeBorder(c, p, p, p, p, cv2.BORDER_CONSTANT, value=255)
